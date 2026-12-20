# Critique, round 2: outside_tools.md

The guard prints `ok` for the page on both exports. Every check below was run on both and printed the
same thing on each. The other inputs used a 4-mode structure: shape `(5, 6, 4, 7)`, Tucker ranks
`(2, 3, 2, 3)`, TT ranks `(1, 2, 3, 2, 1)`, seeds 1 and 2, and a uniform T3 padded to
`N=9, n=5, r=4`.

## The round-1 findings, checked by running code

1. **MUST FIX (a gradient with other ranks): resolved.** The page now says jax checks only the
   number of cores and shows a gradient with first Tucker rank 1 broadcasting with no error. On the
   4-mode structure a TT-rank-1 gradient (`(1, 1, 3, 2, 1)`) also maps with no error and returns TT
   ranks `(1, 2, 3, 2, 1)`, which agrees with the new text. The optax section links back to it.
2. **SHOULD FIX (CG and the gauge): resolved.** The rewritten paragraph is accurate. On the 4-mode
   structure, a non-gauged right-hand side gives `info=300` at `maxiter=300`, and after
   `project_oblique` it gives `info=0`, as the new block shows. The sentence on a non-gauged `x0`
   (right tensor, gauge part kept) matches round 1's measurement. The page's scipy program prints
   nothing to stderr on either export.
3. **SHOULD FIX (the frontend dot product cell): resolved.** The cell is now `u.corewise_inner(v)`,
   linked. On a padded uniform tangent it equals the dot of the ragged flat vectors (`True`).
4. **SHOULD FIX (the hard-coded shape and ranks): resolved.** The program reads the shape and the
   ranks off `ut3_to_t3(x)`. On the 4-mode uniform T3 padded beyond its ranks, the code recovers
   `(5, 6, 4, 7)`, `(2, 3, 2, 3)` and `(1, 2, 3, 2, 1)`. The round trip matches the dense tensor and
   keeps the padded supercore shapes (`True True`).

Findings 5 to 9 (CONSIDER) were all taken. Each new sentence was checked and is accurate: ravel
`u.variations`, the padding in a raveled uniform object, the later `TypeError`, the orthogonal frame
in the intro, "the first 152 entries", the too-small stack shape, and `rtol` from scipy 1.12.

No new findings.

VERDICT: SIGN OFF
