"""K6 part R, step 5: t3toolbox/backend/geometry.py, t3toolbox/backend/optimizers.py (K6_DESIGN_NOTE.md §1, §3, §7.1 part R; prose_edits.md §3).

The replacements of the designer's prototype ``k6/proto_edit_R.py``, its function ``geometry``, verbatim (each
old text asserted exactly once, in memory; nothing written if one fails).

    python3 -B stepR5_geometry_optimizers.py TREE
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


def geometry(root):
    p = 't3toolbox/backend/geometry.py'
    edit(root, p, [
        ("""            use_jit:             bool  = False,             # passed to the loop
            timing:              bool  = False,             # True: a third element, the seconds per pass
    ) -> typ.Union[
        typ.Tuple[
            typ.Tuple,                 # the aligned frame of x0
            typ.Tuple,                 # its centers (Vc, Hc): the old point's, zero-padded (zeros from the zero tensor)
            typ.Tuple[NDArray, ...],   # movements, one per pass, each shape=C
        ],
        typ.Tuple[typ.Tuple, typ.Tuple, typ.Tuple[NDArray, ...], typ.Tuple[float, ...]],   # timing=True: the three, then the seconds per pass
    ]:""", """            use_jit:             bool  = False,             # passed to the loop
            timing:              bool  = False,             # True: the fourth element is the seconds per pass
    ) -> typ.Tuple[
        typ.Tuple,                              # the aligned frame of x0
        typ.Tuple,                              # its centers (Vc, Hc): the old point's, zero-padded (zeros from the
                                                #   zero tensor)
        typ.Tuple[NDArray, ...],                # movements, one per pass, each shape=C
        typ.Optional[typ.Tuple[float, ...]],    # the seconds per pass (() when no pass runs); None unless timing
    ]:"""),
        ("""        ``timing=True`` adds the seconds per pass (``()`` when no pass runs), each from a synchronized start to a
        synchronized end; the frame, centers and movements are those of ``timing=False``, bitwise.\"\"\"
        tucker = tuple(int(B.shape[-2]) for B in x0[0])""",
         """        Four elements always: the fourth is ``None`` unless ``timing=True``, which gives the seconds per pass (``()``
        when no pass runs), each from a synchronized start to a synchronized end; the frame, centers and movements are
        those of ``timing=False``, bitwise.\"\"\"
        tucker = tuple(int(B.shape[-2]) for B in x0[0])"""),
        ("""        centers = padded_frames._fv_padded_centers(old_centers, frame)
        return (frame, centers, movements, seconds) if timing else (frame, centers, movements)""",
         """        centers = padded_frames._fv_padded_centers(old_centers, frame)
        return frame, centers, movements, seconds"""),
        ("""            use_jit:             bool  = False,             # passed to the loop (the whole-loop jit)
            timing:              bool  = False,             # True: a third element, the seconds per pass (None under use_jit)
    ) -> typ.Union[
        typ.Tuple[
            typ.Tuple,   # the aligned frame of x0 at the widths of self.var_masks, prefix masks
            typ.Tuple,   # its centers (Vc_sc, Hc_sc): the old point's, zero-padded (zeros from the zero tensor)
            NDArray,     # movements, (max_passes,)+C, NaN after the last pass
        ],
        typ.Tuple[typ.Tuple, typ.Tuple, NDArray, typ.Optional[typ.Tuple[float, ...]]],   # timing=True: the three, then the seconds per pass
    ]:""", """            use_jit:             bool  = False,             # passed to the loop (the whole-loop jit)
            timing:              bool  = False,             # True: the fourth element is the seconds per pass
    ) -> typ.Tuple[
        typ.Tuple,                              # the aligned frame of x0 at the widths of self.var_masks, prefix masks
        typ.Tuple,                              # its centers (Vc_sc, Hc_sc): the old point's, zero-padded (zeros from
                                                #   the zero tensor)
        NDArray,                                # movements, (max_passes,)+C, NaN after the last pass
        typ.Optional[typ.Tuple[float, ...]],    # the seconds per pass (() when no pass runs); None unless timing, and
                                                #   under use_jit
    ]:"""),
        ("""        ``timing=True`` adds the seconds per pass (``()`` when no pass runs), each from a synchronized start to a
        synchronized end; under ``use_jit`` the whole loop is one program and the fourth element is ``None``. The
        frame, centers and movements are those of ``timing=False``, bitwise.\"\"\"""",
         """        Four elements always: the fourth is ``None`` unless ``timing=True``, which gives the seconds per pass (``()``
        when no pass runs), each from a synchronized start to a synchronized end; under ``use_jit`` the whole loop is
        one program and the fourth element is ``None`` then too. The frame, centers and movements are those of
        ``timing=False``, bitwise.\"\"\""""),
        ("""        centers = _ufv_padded_centers(old_centers, frame)
        return (frame, centers, movements, seconds) if timing else (frame, centers, movements)""",
         """        centers = _ufv_padded_centers(old_centers, frame)
        return frame, centers, movements, seconds"""),
    ])
    p = 't3toolbox/backend/optimizers.py'
    edit(root, p, [
        ('import functools as ft\nimport inspect\nimport math\n', 'import functools as ft\nimport math\n'),
        ("""    * ``aligned_padded_frame(x0, x_old, project, hint, oversampling, oversampled_passes, max_passes, tol,
      alternate, seed, use_jit)`` -- ``(frame, centers, movements)``: the padded frame of ``x0`` from ``x_old``
      (``None``: the zero tensor) aligned with ``hint`` through ``project(frame, hint)``, its centers as ``frame(x)``
      returns them (the old point's zero-padded; zeros from the zero tensor; ``None`` if the geometry has none), and
      the movements; needed by ``padded_start``, ``newton_cg(padded_from=)`` and ``g0_reference='cone'``. One more
      keyword is optional, ``timing=False``: with ``timing=True`` the member returns a fourth element, the seconds
      per pass (``None`` when it cannot read them,
      as under the uniform whole-loop jit). The optimizers pass ``timing`` only to a member whose signature names it
      (a ``**kwargs`` catch-all does not count), so a member without it keeps working: ``newton_cg(timing=True)``,
      the only caller that asks, then reports ``alignment_passes`` and ``reference_passes`` as ``None``.""",
         """    * ``aligned_padded_frame(x0, x_old, project, hint, oversampling, oversampled_passes, max_passes, tol,
      alternate, seed, use_jit, timing)`` -- ``(frame, centers, movements, seconds)``, four elements always: the
      padded frame of ``x0`` from ``x_old`` (``None``: the zero tensor) aligned with ``hint`` through
      ``project(frame, hint)``, its centers as ``frame(x)`` returns them (the old point's zero-padded; zeros from the
      zero tensor; ``None`` if the geometry has none), the movements, and the seconds per pass: ``None`` unless
      ``timing=True`` (and ``None`` then too when the member cannot read them, as under the uniform whole-loop jit);
      needed by ``padded_start``, ``newton_cg(padded_from=)`` and ``g0_reference='cone'``. The optimizers always pass
      the keyword ``timing``, ``True`` only from ``newton_cg(timing=True)``, which reports a member's ``None`` as
      ``alignment_passes`` and ``reference_passes`` of ``None``. A member that does not take ``timing`` meets
      Python's ``TypeError``; one that returns anything but a tuple of four, the optimizers' ``ValueError`` (a
      ``TypeError`` if it is not a tuple), naming this protocol."""),
        ("""    return _aligned_padded_frame(_alignment_member(geom), x0, x_old, _alignment_projector(geom, oracle), batch,
                                 options, use_jit, timing)""",
         """    return _aligned_padded_frame(geom, _alignment_member(geom), x0, x_old, _alignment_projector(geom, oracle),
                                 batch, options, use_jit, timing)"""),
        ("""def _aligned_padded_frame(
        member:   typ.Callable,              # a geometry's aligned_padded_frame
        x0:       Cores,
        x_old:    typ.Optional[typ.Any],
        project:  typ.Callable,              # _alignment_projector(geom, oracle)
        hint:     typ.Any,                   # the batch: the projector's second argument
        options:  typ.Dict[str, typ.Any],    # the set alignment options (unprefixed)
        use_jit:  bool,
        timing:   bool,
) -> typ.Tuple[
    typ.Any,                                 # the aligned frame of x0
    typ.Any,                                 # its centers (None if the member returns none)
    typ.Any,                                 # movements, as the member returns them
    typ.Optional[typ.Tuple[float, ...]],     # the member's seconds per pass, or None
]:
    \"\"\"The optimizers' call of the member. With ``timing``, ``timing=True`` is passed only when the member's
    signature names it: a ``**kwargs`` catch-all is no evidence (it may forward to a loop without the keyword), and a
    diagnostic must not break a working run. Otherwise the call is the untimed one and the seconds are ``None``.\"\"\"
    if timing:
        try:
            parameter = inspect.signature(member).parameters.get('timing')
        except (TypeError, ValueError):      # no signature to read
            parameter = None
        if parameter is not None and parameter.kind in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY):
            return member(x0, x_old, project, hint, use_jit=use_jit, timing=True, **options)
    frame, centers, movements = member(x0, x_old, project, hint, use_jit=use_jit, **options)
    return frame, centers, movements, None""",
         """def _aligned_padded_frame(
        geom:     typ.Any,                   # the fit's geometry: its class names the member in the message
        member:   typ.Callable,              # its aligned_padded_frame
        x0:       Cores,
        x_old:    typ.Optional[typ.Any],
        project:  typ.Callable,              # _alignment_projector(geom, oracle)
        hint:     typ.Any,                   # the batch: the projector's second argument
        options:  typ.Dict[str, typ.Any],    # the set alignment options (unprefixed)
        use_jit:  bool,
        timing:   bool,
) -> typ.Tuple[
    typ.Any,                                 # the aligned frame of x0
    typ.Any,                                 # its centers (None if the geometry has none)
    typ.Any,                                 # movements, as the member returns them
    typ.Optional[typ.Tuple[float, ...]],     # the member's seconds per pass, or None
]:
    \"\"\"The optimizers' one call of the member (``padded_start``, ``newton_cg(padded_from=)``, the ``'cone'``
    reference), with ``timing`` always, and the one check of what it returns: the protocol's four elements
    (:py:class:`Geometry`), a ``ValueError`` for a tuple of another length and a ``TypeError`` for anything else, so
    that a member written to an older protocol is told so where it first answers, and ``padded_start`` passes no other
    shape on. A member that does not take ``timing`` meets Python's own ``TypeError``.\"\"\"
    out = member(x0, x_old, project, hint, use_jit=use_jit, timing=timing, **options)
    if not isinstance(out, tuple) or len(out) != 4:
        given = 'a tuple of %d elements' % len(out) if isinstance(out, tuple) else 'a %s' % type(out).__name__
        raise (ValueError if isinstance(out, tuple) else TypeError)(
            "%s.aligned_padded_frame returned %s; the Geometry protocol's member returns four elements, (frame, "
            "centers, movements, seconds), seconds None unless timing=True (see t3toolbox.backend.optimizers.Geometry)"
            % (type(geom).__name__, given))
    return out"""),
        ("""    frame, _centers, movements, pass_seconds = _aligned_padded_frame(member, x0, None, project, batch, options,
                                                                     use_jit, timing)""",
         """    frame, _centers, movements, pass_seconds = _aligned_padded_frame(geom, member, x0, None, project, batch,
                                                                     options, use_jit, timing)"""),
        ("""    run nested inside a callback, are counted too. The geometry member ``aligned_padded_frame`` is
    asked for its seconds per pass only when its signature names ``timing`` (see :py:class:`Geometry`). With""",
         """    run nested inside a callback, are counted too. The geometry member ``aligned_padded_frame`` is
    asked for its seconds per pass with ``timing=True`` (see :py:class:`Geometry`). With"""),
    ])


geometry(sys.argv[1])
# The review's n1 (K6_DESIGN_REVIEW_r2.md): the member's refusal, the protocol's text and the helper's docstring say
# "a tuple of four elements" (a list of four is refused too).
P = 't3toolbox/backend/optimizers.py'
t = F[P]
t = sub(t, """      alternate, seed, use_jit, timing)`` -- ``(frame, centers, movements, seconds)``, four elements always: the
      padded frame of ``x0`` from ``x_old`` (``None``: the zero tensor) aligned with ``hint`` through
""", """      alternate, seed, use_jit, timing)`` -- a tuple of four elements always, ``(frame, centers, movements,
      seconds)``: the padded frame of ``x0`` from ``x_old`` (``None``: the zero tensor) aligned with ``hint`` through
""", 'n1: the protocol')
t = sub(t, """    reference), with ``timing`` always, and the one check of what it returns: the protocol's four elements
""", """    reference), with ``timing`` always, and the one check of what it returns: the protocol's tuple of four elements
""", 'n1: the helper')
t = sub(t, """            "%s.aligned_padded_frame returned %s; the Geometry protocol's member returns four elements, (frame, "
            "centers, movements, seconds), seconds None unless timing=True (see t3toolbox.backend.optimizers.Geometry)"
""", """            "%s.aligned_padded_frame returned %s; the Geometry protocol's member returns a tuple of four elements, "
            "(frame, centers, movements, seconds), seconds None unless timing=True (see "
            "t3toolbox.backend.optimizers.Geometry)"
""", 'n1: the message')
F[P] = t
F.write()
