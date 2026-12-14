# Critique r2: docs/howdoi/reproducible.md

The guard prints "ok" in all four check runs (branch and main exports, under the t3toolbox and
tttt environments).

## Earlier findings, verified

- r1.1 (BLAS stated as fact): fixed. Lines 227-229 now say "may".
- r1.2 (which numpy stream): fixed (lines 225-227).
- r1.3 (the frame explanation): fixed (lines 256-258). The code is unchanged, and on the 15
  inputs from r1 it still prints `True / False / False True`.
- r1.5 (comparing tangent vectors): fixed for ragged vectors. For uniform vectors it is wrong;
  see finding 1 below.
- r1.6 (saving tangent vectors in the backend): fixed. `ufv_save` and `ufv_load` round-trip a
  uniform frame and its variations, including `shape` and masks. I checked this on a 4-mode input
  on both exports.
- r1.8 (mixed random sources in the uniform backend program): fixed. `draw()` now draws only
  from the global state, and the program prints `True True / True` in all four runs.
- r1.9 (cuts): done as asked. See the section on length.

## New findings

1. **MUST FIX. Table row "Compare a tangent vector from elsewhere" (line 25): the uniform
   spelling is wrong, and the natural uniform version gives a silent wrong answer.**

   Lines 13-14 say a frontend spelling is the same for ragged and uniform objects "except where
   marked", and this row has no mark. But `UT3Tangent` has no `to_t3`: it has `to_ut3`. With
   `to_ut3` and no squash, the comparison returns the wrong answer for two vectors that are the
   same tensor.

   The test: a 4-mode `(6, 7, 8, 9)` T3, its rounding `z`, `u = UNIFORM_MANIFOLD.randn(frame(ux))`,
   and `m = UNIFORM_MANIFOLD.transport(u, frame(uz))`. Run on both exports and both environments:
   - `hasattr(u, 'to_t3')` is False.
   - `u.to_ut3().allclose(m.to_ut3())` is **False**, although `np.allclose(u.to_dense(), m.to_dense())` is True.
   - `u.to_ut3().squash_tails().allclose(m.to_ut3().squash_tails())` is True.
   - The vector rewrapped into the other frame without transport still gives False after the
     squash, as it should.

   This is the settled fact about squashing after `to_ut3`, already in
   `checking.md#uniform-tangent-vectors` (its table, line 32, has "through `utv_to_ut3`, then
   `ut3_squash_tails`").

   Fix:
   - Frontend cell: add "uniform: `u.to_ut3().squash_tails().allclose(v.to_ut3().squash_tails())`".
   - Uniform backend cell: "through `utv_to_ut3`, then `ut3_squash_tails`".
   - Point the uniform "more" link at
     [checking.md#uniform-tangent-vectors](checking.md#uniform-tangent-vectors).

## Length (469 lines, of which about 80 are the See also and API reference sections)

I asked for about 100 lines of cuts. The writer made every cut I named; the net change is smaller
because r1's own SHOULD FIX findings added material: the tangent row, the ValueError
demonstration, and the `*_like` links. I went through the body again section by section:

- **Introduction and table (lines 1-29): justified.** The two compare rows and the "keep" row
  carry this page's main lessons.
- **Seed the random state (31-124): justified.** It has four blocks, each answering a different
  question: whether a seed fixes draws, why a later draw changed, why the uniform or stacked draw
  differs, and whether other operations disturb the state.
- **Use your own generator (126-188): justified.** The uniform-tangent block (172-188) is the
  only frontend recipe for the masks a uniform tangent vector needs, and a reader cannot easily
  find it elsewhere.
- **Jax arrays (190-219): justified.** It is one block plus the sentence on jax versions.
- **On another machine (221-306): justified.** It is the core of the page. "Keep a result
  exactly" partly repeats create.md, but the scope asks for it, and the `T3Tangent.save` line
  ties it to the frame lesson just above.
- **The two backend sections (308-386): justified.** They have two blocks and one block, with no
  repetition of other pages now that the save blocks are gone.

No further cut is required. What remains is the length the task needs across the three columns.

VERDICT: REVISE
