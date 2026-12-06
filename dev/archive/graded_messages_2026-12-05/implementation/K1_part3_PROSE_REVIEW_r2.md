SIGN OFF

# K1 part 3, prose review, round 2

Reviewer 6 (Claude), 2026-12-01. I re-read the revised §2 (`git diff` of `k1/prose_edits.md`: only the paragraphs
below and the status line changed) against `K1_part3_PROSE_RESPONSE_r1.md` and ruling 51.

- **1 (the caution): resolved.** "Computed on the Taylor data ... weighs slot `k` by `k!` more than the relative
  misfit; computed on the derivative data ... gives the derivatives' relative misfit exactly". My own
  `part3_math.py`, rerun, agrees: both statements pass at `(3,)`, `(1, 2)` and `(2, 1)`, and `1/|y|` is not the same
  array in the two coordinates. The four "the same in both coordinates" now read "a full weight chosen for the
  derivative residuals is passed as it is".
- **2 (the fit): resolved.** The bold transitional sentence is true on part 3's tree, which I tried on the working
  tree for probe, apply and entries, `C = ()` and `(2,)`, ragged and uniform:
  - a probe block weight written out to `z`'s shape passes the batch's `check` and runs through
    `LeastSquaresOracle().query`, with the same `f` as the engine given the block weight itself;
  - apply and entries weights made by `blocks_to_weight` run likewise;
  - the probe `blocks_to_weight` weight is refused at the engine.

  The "pass it to the fit" sentences are the slice's final text, which the transitional sentence covers on this tree.
  I find no other statement about the fit that part 3's tree does not support. §7's part-4 item deletes the sentence.
- **3 to 7: resolved as answered.**
  - 3: the kind rule is scoped.
  - 4: `derivative_block_weight_to_taylor` says it checks shapes only, with the coincidence named.
  - 5: `:936` is in §2.8.
  - 6: settled without an edit (§2.0, §2.9).
  - 7: the dispatch rule is per function in §2.9, with a jax block weight beside numpy data, and the zero or
    underflowing weight of the inverse is kept tested.
  - §2.8's item 2 now matches my run.
- **Nothing else moved.**
  - The module docstring's unchanged lines are still exactly the 92 listed (my `difflib`, rerun).
  - No after-line is over 120 columns (the module docstring's longest is 119; the one longer line in §2 is
    `check_data`'s before).

A nit, not a finding: the re-fill of `prepare_apply_derivative_data`'s first paragraph splits the literal ``F + W +
C`` across two lines, the second starting with "+". It renders correctly; the build may re-fill those two lines to keep
the literal whole.
