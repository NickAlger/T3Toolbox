"""K6 part R, step 7: the three pages (K6_DESIGN_NOTE.md §6; prose_edits.md §3, R87 to R90).

The prose's words, replaced as whole lines: the prototype's old texts end mid-line, so the rest of each line is carried
into the new text and its paragraph re-wrapped at 120 columns (the words unchanged). The glossary's `ℓ` row is a table
row (one line, longer than 120 before and after).

    python3 -B stepR7_pages.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])

P = 'docs/fitting_and_optimization.md'
F[P] = sub(F[P], """- A custom geometry's `aligned_padded_frame` is asked for its seconds per pass only when its signature names `timing`;
  otherwise `alignment_passes` and `reference_passes` are `None` (the alignment is still timed whole). Under the
  uniform whole-loop jit they are `None` too ([`aligned_padded_frame.md`](aligned_padded_frame.md#jit-or-eager)).
""", """- A geometry's `aligned_padded_frame` takes `timing` and returns four elements, the seconds per pass last; a custom
  member that cannot read them returns `None` there, and `alignment_passes` and `reference_passes` are then `None`
  (the alignment is still timed whole). Under the uniform whole-loop jit they are `None` too
  ([`aligned_padded_frame.md`](aligned_padded_frame.md#jit-or-eager)).
""", 'R87: the timing caution')

P = 'docs/aligned_padded_frame.md'
F[P] = sub(F[P], """**Timing the passes.** Both geometry members take `timing=False`; with `timing=True` they return a third element, the
seconds of each pass, each from a synchronized start to a synchronized end (so on jax it is the pass's work, not its
dispatch). `newton_cg(timing=True)` reports them as `alignment_passes` and `reference_passes`
([Timing a Newton run](fitting_and_optimization.md#413-timing-a-newton-run)). Only a host loop can be clocked by
pass: the ragged loop (eager, or around its jitted step) and the uniform loop when run eagerly. Under the uniform
whole-loop jit the passes are one program, so the third element is `None` (`newton_cg` still times the alignment
whole). The public loops (`fv_aligned_padded_frame`, `ufv_aligned_padded_frame`) and `padded_start` do not take
`timing`.
""", """**Timing the passes.** Both geometry members take `timing` and return four elements, `(frame, centers, movements,
seconds)`; the fourth is `None` unless `timing=True`, when it holds the seconds of each pass, each from a synchronized
start to a synchronized end (so on jax it is the pass's work, not its dispatch). `newton_cg(timing=True)` reports them
as `alignment_passes` and `reference_passes`
([Timing a Newton run](fitting_and_optimization.md#413-timing-a-newton-run)). Only a host loop can be clocked by
pass: the ragged loop (eager, or around its jitted step) and the uniform loop when run eagerly. Under the uniform
whole-loop jit the passes are one program, so the fourth element is `None` then too (`newton_cg` still times the
alignment whole). The public loops (`fv_aligned_padded_frame`, `ufv_aligned_padded_frame`) and `padded_start` do not
take `timing`.
""", 'R88, R89: timing the passes')

P = 'docs/glossary.md'
F[P] = sub(F[P], """(`rescale_direction`'s `length`:""", """(`probe_rescale_direction`'s and `apply_rescale_direction`'s `length`:""",
           'R90: the row of ℓ')
F.write(long_lines=1)
