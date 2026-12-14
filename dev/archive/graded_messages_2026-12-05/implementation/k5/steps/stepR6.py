"""K5 part R, step 6: the annotations of the data-space steps (k5/prose_edits.md §1, its last paragraph on
``sampling_steps``; the part R closer, 2026-12-04).

An object of the type of ``z`` (ragged for probe on the ragged layout, packed for probe on the uniform one, one array
for apply and entries) loses its ``typ.Any``: ``RaggedOrPacked`` where the form passed is the form returned
(``w_tilde_step``'s ``r``, ``r_step``'s ``z``, and ``_with_K``'s ``full_weight``, which it returns placed in the form
it was given: build notes, the closer's reading), the written union where it is only read (``_modes``,
``_weighted_sum``, ``Jp_norm_sq_step``, ``f_step``, ``r_block_sumsq_step``, the weights of ``w_tilde_step``,
``r_step``'s ``y``). A type too long for its column takes its own line, its comment on the lines below in the comment
column (the style note's rule; the engine's signature is the model). No code changes. The comments keep their words,
but that ``Jp_norm_sq_step``, ``f_step`` and ``r_block_sumsq_step`` name the packed probe form their argument has
taken since the data-space steps became single operations (they named the ragged one only), as ``w_tilde_step`` and
``r_step`` already did.

    python3 -B stepR6.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
SS = 't3toolbox/backend/sampling_steps.py'
t = F[SS]

UNION = 'typ.Union[typ.Sequence[NDArray], NDArray]'
OPT_UNION = 'typ.Optional[typ.Union[typ.Sequence[NDArray], NDArray]]'

t = sub(t, '''def _modes(
        kind:          str,                     # 'probe' | 'apply' | 'entries'
        value:         typ.Any,                 # of the type of z: probe len=d (or packed (d,)+...),
                                                #   elm_shape=F+W+[K]+C+(Ni,); apply F+W+[K]+C; entries W+[K]+C
        block_weight:  typ.Optional[NDArray],   # probe (d,)+F; apply F; entries (); None = ones
        full_weight:   typ.Any,                 # of the type of z with [K] placed (_with_K); None = ones
        xnp,
''', '''def _modes(
        kind:          str,                     # 'probe' | 'apply' | 'entries'
        value:         %s,
                                                # of the type of z: probe len=d (or packed (d,)+...),
                                                #   elm_shape=F+W+[K]+C+(Ni,); apply F+W+[K]+C; entries W+[K]+C
        block_weight:  typ.Optional[NDArray],   # probe (d,)+F; apply F; entries (); None = ones
        full_weight:   %s,
                                                # of the type of z with [K] placed (_with_K); None = ones
        xnp,
''' % (UNION, OPT_UNION), '_modes')

t = sub(t, '''def _with_K(
        full_weight:  typ.Any,              # of the type of z with no K: probe len=d or (d,)+F+W+C+(N,);
                                            #   else F+W+C or W+C
        kind:         str,
        lens:         contractions.GroupLengths,
) -> typ.Any:                               # the full weight with lens.K size-1 axes after F + W
''', '''def _with_K(
        full_weight:  typ.Optional[RaggedOrPacked],     # of the type of z with no K: probe len=d or
                                                        #   (d,)+F+W+C+(N,); else F+W+C or W+C; None = ones
        kind:         str,
        lens:         contractions.GroupLengths,
) -> typ.Optional[RaggedOrPacked]:                      # the full weight with lens.K size-1 axes after F + W, its form
''', '_with_K')

t = sub(t, '''def _weighted_sum(
        kind:          str,
        value:         typ.Any,                 # of the type of z (r, or Jp with K)
        block_weight:  typ.Optional[NDArray],   # (d,)+F | F | (): on the leading axes, no placement; None = ones
        full_weight:   typ.Any,                 # placed against value (with K where value has it); None = ones
        n_sum:         int,                     # the leading axes summed: the jet axes and W
''', '''def _weighted_sum(
        kind:          str,
        value:         %s,
                                                # of the type of z (r, or Jp with K)
        block_weight:  typ.Optional[NDArray],   # (d,)+F | F | (): on the leading axes, no placement; None = ones
        full_weight:   %s,
                                                # placed against value (with K where value has it); None = ones
        n_sum:         int,                     # the leading axes summed: the jet axes and W
''' % (UNION, OPT_UNION), '_weighted_sum')

t = sub(t, '''def Jp_norm_sq_step(
        Jp:            typ.Any,                 # of the type of z: probe len=d, elm_shape=F+W+K+C+(Ni,); apply F+W+K+C
        block_weight:  typ.Optional[NDArray],   # one per block: probe (d,)+F, apply F, entries (); None = ones
        full_weight:   typ.Any,                 # of the type of z, no K (placed here); None = ones
''', '''def Jp_norm_sq_step(
        Jp:            %s,
                                                # of the type of z: probe len=d, elm_shape=F+W+K+C+(Ni,) (or packed
                                                #   (d,)+F+W+K+C+(N,)); apply F+W+K+C
        block_weight:  typ.Optional[NDArray],   # one per block: probe (d,)+F, apply F, entries (); None = ones
        full_weight:   %s,
                                                # of the type of z, no K (placed here); None = ones
''' % (UNION, OPT_UNION), 'Jp_norm_sq_step')

t = sub(t, '''def w_tilde_step(
        r:             typ.Any,                 # of the type of z: probe len=d (or packed), elm_shape=F+W+[K]+C+(Ni,);
                                                #   apply F+W+[K]+C
        block_weight:  typ.Optional[NDArray],   # one per block: probe (d,)+F, apply F, entries (); None = ones
        full_weight:   typ.Any,                 # of the type of z, no K (placed here); None = ones
        *,
        lens:          contractions.GroupLengths,
        order:         typ.Tuple[int, ...],
        form:          str,
        kind:          str,
) -> typ.Any:                                   # the seed: Y in the engine's turned coordinates, the type of z
''', '''def w_tilde_step(
        r:             RaggedOrPacked,          # of the type of z: probe len=d (or packed), elm_shape=F+W+[K]+C+(Ni,);
                                                #   apply F+W+[K]+C
        block_weight:  typ.Optional[NDArray],   # one per block: probe (d,)+F, apply F, entries (); None = ones
        full_weight:   %s,
                                                # of the type of z, no K (placed here); None = ones
        *,
        lens:          contractions.GroupLengths,
        order:         typ.Tuple[int, ...],
        form:          str,
        kind:          str,
) -> RaggedOrPacked:                            # the seed: Y in the engine's turned coordinates, r's form
''' % OPT_UNION, 'w_tilde_step')

t = sub(t, '''def r_step(
        z:      typ.Any,                    # of the type of z: probe len=d (or packed), elm_shape=F+W+C+(Ni,); apply F+W+C
        y:      typ.Any,                    # the data, of the type of z: z's shape, C axes 1 or full (checked on entry)
        *,
        lens:   contractions.GroupLengths,
        order:  typ.Tuple[int, ...],
        form:   str,
        kind:   str,
) -> typ.Any:                               # r = z - y, of the type of z
''', '''def r_step(
        z:      RaggedOrPacked,             # of the type of z: probe len=d (or packed), elm_shape=F+W+C+(Ni,);
                                            #   apply F+W+C
        y:      %s,
                                            # the data, of the type of z: z's shape, C axes 1 or full (checked on entry)
        *,
        lens:   contractions.GroupLengths,
        order:  typ.Tuple[int, ...],
        form:   str,
        kind:   str,
) -> RaggedOrPacked:                        # r = z - y, of the type of z, z's form
''' % UNION, 'r_step')

t = sub(t, '''def f_step(
        r:             typ.Any,                 # of the type of z: probe len=d, elm_shape=F+W+C+(Ni,); apply F+W+C
        block_weight:  typ.Optional[NDArray],   # one per block: probe (d,)+F, apply F, entries (); None = ones
        full_weight:   typ.Any,                 # of the type of z; None = ones
''', '''def f_step(
        r:             %s,
                                                # of the type of z: probe len=d, elm_shape=F+W+C+(Ni,) (or packed
                                                #   (d,)+F+W+C+(N,)); apply F+W+C
        block_weight:  typ.Optional[NDArray],   # one per block: probe (d,)+F, apply F, entries (); None = ones
        full_weight:   %s,
                                                # of the type of z; None = ones
''' % (UNION, OPT_UNION), 'f_step')

t = sub(t, '''def r_block_sumsq_step(
        r:             typ.Any,                 # Y*, of the type of z: probe len=d, elm_shape=F+W+C+(Ni,); apply F+W+C
        block_weight:  typ.Optional[NDArray],   # one per block: probe (d,)+F, apply F, entries (); None = ones
        full_weight:   typ.Any,                 # of the type of z; None = ones
''', '''def r_block_sumsq_step(
        r:             %s,
                                                # Y*, of the type of z: probe len=d, elm_shape=F+W+C+(Ni,) (or packed
                                                #   (d,)+F+W+C+(N,)); apply F+W+C
        block_weight:  typ.Optional[NDArray],   # one per block: probe (d,)+F, apply F, entries (); None = ones
        full_weight:   %s,
                                                # of the type of z; None = ones
''' % (UNION, OPT_UNION), 'r_block_sumsq_step')

F[SS] = t
F.write()
