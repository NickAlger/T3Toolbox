# The math notes and the paper (long horizon)

Not a unit: work on the mathematical notes in `docs/*.tex` and on the toolbox's reference paper, independent of
releases.

| Item | What | Where |
|---|---|---|
| The deferred glossary rows | 62 rows of the 2026-11-15 docs pass wait for each `.tex` note's next rebuild (`exact_hessian_two_hole` 37, `padded_frame_cone` 12, `pad_safe_svd` 8, `symmetric_probe_derivatives` 4, `shared_t3_math` 1), and 7 rows fixed by hand are still marked deferred. `padded_frame_cone.tex:51` says 2026.4.0; `pad_safe_svd.tex` 29, 336 cite an archived path. The removal of the `'cone'` reference on 2026-12-20 changes what `padded_frame_cone.tex` describes. Unverified against today's notes | `glossary_rows_waiting_on_math_notes.md` (this folder) |
| The toolbox reference paper (target ACM TOMS) | Walk the 11 groups; the "design principles" thread; group 6 (sampling) in Taylor form. Written 2026-07; much of the library has changed since | `paper_scope.md` (this folder); `dev/archive/docs_bugs_ci_2026-12-21/bugs/carried_over.md`, 08 §5c item 23 |
| A `.tex` note on the sampling variables | Part of the release docs' new material | `dev/units/release_docs/README.md` |
