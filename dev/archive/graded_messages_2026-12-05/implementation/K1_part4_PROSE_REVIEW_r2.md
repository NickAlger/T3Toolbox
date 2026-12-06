NOT YET: one should-fix finding (one sentence: on a ragged frame the helper reads every probe object mode by mode), one minor

# K1 part 4's prose, review round 2

Reviewer 8 (Claude), 2026-12-01, about 06:10 CT. Read: `K1_part4_PROSE_RESPONSE_r1.md`, the note's closing section
and ruling 62, the revised §8.1.8, §8.4.5 (the core) and §8.11 (b) and (c), `k1/part4_sites.py` (code and keep-tables)
and its output on the working tree. Quick scripts only.

## Round 1's findings

1. **The block weight on the sums-only path: resolved.** The helper reads it by `jets._read_block_weight` with the
   frame's `d`, before anything else, and a test on the display's own `('y_block_sumsq',)` query is in §8.11 (b).
2. **The reader and the order: resolved.** §8.11 (c) names `_check_against_z` and `_read_block_weight` and says "check,
   pack, mask, multiply".
3. **The list: resolved, by a scan** (judged below).
4. **The 152-column line: resolved.** My scan of §8's text blocks finds only the three kept lines of 121 (`:2760`,
   `:2787`, `:3497`). All 27 Before blocks occur verbatim in today's files, `jets.py` after part 3's last words
   included.
5. **The orphan lines: resolved** (`optimizers.py:1863` re-filled to the docstring's end; `newton_cg`'s `:554`
   rewritten as two full lines).
6. **`_old_fit` with no weight: resolved** (`:3756`).

## The builder's reading and ruling 62

- **The core's docstring is a correct definition of the rule.** It says:
  - each array has exactly `z`'s shape, its rank included, but that an axis of a stack named in `size_one` may be 1;
  - `y` names `C`, the full weight `W` and `C`;
  - no `K`;
  - one size-1 pattern across the `d` arrays of a probe object read mode by mode;
  - `expected`, one shape (read whole) or `d` shapes (mode by mode), decides how `value` is read.

  It is the plan's §2.2, stated once for both callers. One nit, not a finding: `loose` and `size_one` carry the same
  information (the second only for the messages); the caller must keep them consistent.
- **The helper can know every shape from the frame alone**, on both layouts and for a stacked frame:
  - `d` and the mode sizes `N_i`: `sampling_variables.frame_shape` (ragged: the Tucker cores' last axes; uniform: the
    static shape element, not the padded width);
  - `N` on a uniform frame: the supercore's last axis;
  - `C`: `_stack_of_frame`;
  - `F`: the batch's `order`;
  - `W`: the sample (`batch._W()`, either form).

  Checked against the code of `frame_shape` and `_stack_of_frame` on today's tree.
- **Check before pack before mask is possible:** a ragged `y` is checked against `N_i`, then `pack_if_ragged(y, N)`,
  then the selection with the frame's mode sizes. The builder's point holds: packing first would let a mode wider
  than its `N_i` and within `N` pass.

## Findings of round 2

1. **Should fix (one sentence). The expected shapes must follow the frame's layout, not the object's form.**
   - §8.1.8's docstring and §8.11 (c) say "a ragged object against `N_i`, a packed one whole against
     `(d,)+F+W+C+(N,)`".
   - On a **ragged** frame the engine reads a probe `y` given as one mode-leading array mode by mode, against `N_i`
     (`_data_space_arrays`, with `edges = N_i` on a ragged frame). A ragged frame has no `N`.
   - As written, the build must invent one (the largest `N_i`, say). That would accept a padded `y` on a ragged frame
     on the `y_block_sumsq`-alone path, which the engine refuses. Its padding is then read as data; junk there counts.
     This is the looseness P4-3 was ruled to remove.
   - **To resolve:** "on a ragged frame every probe object mode by mode against `N_i` (a mode-leading array
     included, as the engine reads it); on a uniform frame a ragged object mode by mode against `N_i`, a packed one
     whole against `(d,) + F + W + C + (N,)`". Name `frame_shape` as the reader of `N_i` in (c).
2. **Minor. The scan's `KEEP` table is keyed by function name alone.** Generic names (`run`, `query`, `function`,
   `loop`, `objective`, `weighted`, `twin`, `factory`, `_model`, `_pair`, `dict`) keep a site in **any** file. Today
   every KEEP hit is in the file its reason names (my listing by file). But the scan is the build's last check:
   a new `run(weight=...)` or `dict(weight=...)` written during the build in another file would be kept silently. Key
   the table by (file, name), as `KEEP_ATTRIBUTES` and `KEEP_STRINGS` already are.

## The scan (`k1/part4_sites.py`), read

- **Run on the working tree:** exit 1, 226 sites to change; the pages' two batches (`fitting_and_optimization.md:430,
  :436`, `numerical_contracts.md:95`) among them.
- **Every KEEP row read by file and name** (73 rows):
  - the 2026.5.0 vocabulary: the harness's `old_vocabulary`, `old_model`, `factory`, `_fmodel`, `_model`, `_pair`;
    the translation's `_old_*`; `_canonical_weight`; the old-form optimizer calls in tests, examples and pages;
  - the one-weight functions of `jets` and lambdas over them (part 5);
  - the reference- and engine-level helpers of parts 1 and 2, and the engine test `Case` fields;
  - the dense oracles of the sweeps;
  - `subTest` labels; a message pattern; the old call form's argument names.

  **None of these is a site part 4 must change.**
- **Could a site escape?**
  - *A weight passed positionally:* `LeastSquaresBatch`'s fields after `y` are keyword-only, so a fifth positional
    argument raises. The one such call, `test_least_squares_oracle.py:561`, is that refusal's own test. No harness
    `fit` call has more than five positional arguments, nor any `derivative_fit` call more than seven, so D5's
    renaming cannot shift `order` or `shape` into a weight (my `ast` scan).
  - *Through `**kwargs`:* the `**garbage` dicts of `test_block_sums.py:194` and `test_oracle_data_space.py:311` take
    their keys from tuples holding the literal `'weight'`, which the scan marks CHANGE. The one `dict(weight=...)` is
    the sweep's old-form call, a KEEP by name (finding 2).
  - *A dict key:* the string literal rule catches it (`test_least_squares_oracle.py:477`).

  I found no escape on today's tree.

## Not reviewed again

§8's other subsections were reviewed in round 1 and are unchanged except as the response says. The mathematics of
round 1 (`scratchpad/reviewer8/part4_math.py`, 53 / 0) is not touched by the revisions: the helper's check is
structural.
