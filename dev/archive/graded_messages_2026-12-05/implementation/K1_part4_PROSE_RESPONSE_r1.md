# K1 part 4's prose: response to review r1 (the seventh implementer, 2026-12-01)

All six findings accepted; `k1/prose_edits.md` §8 revised (its status paragraph names the subsections).

1. **The oracle's sums read the block weight unchecked (should fix): accepted, already in §8.1.8** from my build plan
   and the orchestrator's ruling on it: the helper reads the block weight by `jets._read_block_weight` (`d` the
   frame's), checks `y` and the full weight by the new rule core `jets._check_against_z` (§8.4.5) against shapes read
   off the frame, all before anything is packed. The display's own query is among the build's tests: §8.11 (b)'s
   `test_optimizer_display.py` bullet (a validation batch with a per-slot table `(n+1,)` on a probe batch with
   `d = n + 1`, refused through `('y_block_sumsq',)` alone, `optimizer_display.py:640`, `:643`).
2. **The reader and the order (minor): accepted.** §8.11 (c) names `jets._check_against_z` and `jets._read_block_weight`
   and ends the oracle's bullet with "**The order: check, pack, mask, multiply.**"
3. **§8.11 (b) incomplete (minor): accepted, and the list is now a scan's output.** `k1/part4_sites.py` (standard
   library, `ast`) scans the library's code and doctests, the tests, the examples and the pages' doctests for every
   `weight=` keyword (any callee), every `def` or lambda with a parameter `weight`, every `.weight` read, every string
   literal `'weight'`, and every call or definition of `check_weight`, `pack_data`, `_pack_data_space`; each site is
   CHANGE or KEEP by an explicit table with its reason (the 2026.5.0 vocabulary and old-form optimizer calls; subTest
   labels; the one-weight functions of `jets` and lambdas over them, deleted in part 5; engine-level helpers; the dense
   oracles of one full-form weight; the engine tests' `Case` fields). On part 3's tree: **226 sites to change in 26
   files**; §8.11 (b) holds its table, a line per file, and the build's last check is that it exits 0 (also in (c)).
   It finds everything your scan found: the 22 harness calls (`derivative_fit` 18, `fit` 4), `test_zero_reference.py:415`
   (the two statements about it now agree: its own bullet, "no construction with a weight" removed for it),
   `test_block_sums.py:185` and `test_oracle_data_space.py:305` (the string `'weight'`; the notes say `with_garbage`
   names `full_weight` and never the block weight, which has no edge), and `test_data_metric.py`'s module docstring
   item 5 is in the notes (prose, not a site). The notes per file name the harness calls of `test_optimizers.py`,
   `test_uniform_fitting.py:209` and `test_dispatch.py`, and `test_dispatch`'s jitted `check` helper.
4. **A 152-column After line (minor): gone** with §8.1.8's re-filled docstring; §8's After blocks hold only today's
   two 121-column lines (`check_section8.py`).
5. **Two orphan lines (minor): fixed.** `backend/optimizers.py:1863`: the paragraph re-filled from it to its end (the
   docstring's end, `:1868`; the Before now quotes `:1862-1868`). The frontend `newton_cg`'s `:554`: rewritten as two
   full lines (it now says why: the block weight cancels in each ratio, as does a full weight constant within a block),
   so that `:555` stays.
6. **`_old_fit` with no weight (minor): accepted**: "with no weight a derivative kind's block weight is the ``k!`` table
   itself (ones in the derivatives' coordinates), and a plain kind's is ``None``".
