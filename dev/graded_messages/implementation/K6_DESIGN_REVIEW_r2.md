SIGN OFF. Round 1's three should-fix findings and five minors are closed on a prototype I remade myself; two new minors below, for the builder.

# K6 design review, round 2

Reviewer (Claude), 2026-12-04, on `K6_DESIGN_NOTE.md` revision 1, `k6/prose_edits.md` and
`K6_DESIGN_RESPONSE_r1.md`, with the orchestrator's decision 161 (at `b26d8d67`).

**Prototypes.** I remade parts A and R from `git archive 533168b7` with the designer's revised scripts:
`proto_edit.py ROOT A`; then `proto_edit.py ROOT A`, `proto_edit_R.py ROOT` and `partT_pages_examples.py ROOT`.

## 1. Round 1, checked

**Values** (my `k6_today.py`, base against the new names):
- On A and on R, **359 arrays bitwise and dtype-equal, 0 differ**. Round 1 paired 425; the 66 fewer are the rows S2
  now refuses (below).
- On A, the old names are untouched: all 352 rows that are not new-name rows give the base's verdict and words, and
  644 of 644 old arrays are equal. Part A changes nothing that ran before.
- The designer's battery, rerun on my A: 5,620 cases, 0 differ. Its refusal table, rerun on my R: 149 of 149.

**S1, the member's return: closed.** `member_arity.py` on R, through `padded_start` and `newton_cg(padded_from=)`:
- members returning two, three or five elements each get the library's `ValueError`, naming the class, "a tuple of
  N elements", the four elements and `t3toolbox.backend.optimizers.Geometry`;
- a list of four gets a `TypeError` in the same words;
- the stock member's `padded_start` still returns three;
- members without `timing` keep Python's `TypeError`, as ruled.

**On your question about a list of four.** A duck-typed member returning a list did run before K6, both in 2026.5.0
and today: the optimizers unpacked by assignment, or passed a timed result through. But every such member returns two
or three elements and fails K6's count anyway. A list of four could only come from a member written to K6's protocol.
Refusing it breaks nothing that runs and keeps the protocol one type, so I see no reason against it. See n1 for the
words.

**S2, counts: closed.** Every per-mode pairing in the modules K6 rewrites is found and closed. My own `ast` walk for
`zip(` on R's `jets.py`, `data_preparation.py` and `fitting.py` finds nine calls:
- **two not per-mode:** a shape comparison in `_read_full_weight`; the batch's pytree fields;
- **already checked:** `affine_jet` (its `len(p) != d` check) and `check_coordinate_scales` (`len(scales) != d`);
- **now checked by `_require_same_count`:** the four in `probe_rescale_coordinates`, `apply_rescale_coordinates` and
  `t3_unscale_coordinates`;
- **`fitting.probe_rescale_coordinates`' `zip(y, widths)`:** after its count check.

The index pairings in `jets` (`_probe_pairs`, `affine_jet`'s last line) sit after their count checks.

On R, the rows my round 1 named are now refused:
- `y_short` and `sample_short` in both tiers: "y has 2 arrays (modes) but sample has 3; they are paired mode by mode";
- `scales_short` in the backend;
- `t3_unscale_coordinates` with short scales;
- `y_wrong_edge` in the frontend: "y (mode 0) ... whose last axis is not the mode size of the sample there".

The texts that said a short list drops modes are gone (`grep` on R: none left).

**S3, the page: closed.** `docs/aligned_padded_frame.md` "Timing the passes" now says four elements, the fourth `None`
unless timed (and under the whole-loop jit). My own `grep` on R, for the arity phrases, "seconds per pass",
"signature names" and the tuple forms across library, docs, examples and tests, finds no false sentence left in the
library or the pages. The `(frame, movements)` lines are the public loops', not the member's, as the note says. It
finds three in the tests: n2.

**m1 to m5: closed.**
- m1: `X` is defined where it is written.
- m2: an apply face given a `PackedVectors` names "on its .unpack()" (my record: all nine such rows), and `refusals.py`
  now runs every fix to its end.
- m3: `order`'s role is said in both coordinate docstrings.
- m4: `t3_unscale_coordinates` given a uniform `x` gives a `TypeError` naming `ut3_unscale_coordinates`.
- m5: recorded in §9.

## 2. New findings (minor; for the builder, no further round needed)

- **n1. The member's refusal does not say "tuple".** It says "the Geometry protocol's member returns four elements,
  (frame, centers, movements, seconds)". For the list case, the reader is left to infer why four elements were
  refused. Write "returns a tuple of four elements" in the message, the prose §0 row and the protocol's text.
- **n2. Three test texts still state the member's old arity.** The design's scan (§6) excluded the tests:
  - `tests/backend/test_padded_start.py:43`, the module docstring: "both members return three elements";
  - `:639`, a test docstring: "Off ...: (frame, centers, movements)";
  - `tests/test_dispatch.py:3494`, "The uniform member's third element is None", and the comment at `:3517`.

  Each belongs to a test in the note's part R table; the builder rewrites them with those tests (comments are content).

## 3. For the build

**Do the note and the prose stand on their own for fresh builders? Yes, for the library.** Part A's and part R's
changes are scripted (`proto_edit.py`, `proto_edit_R.py`, `partT_pages_examples.py`), and every text is in prose §0 to
§4. The builder turns these into `k6/steps/` in the arc's form.

Two things are not scripted and will take the most care:
- **Part T's test conversions.** The 93 call sites (each listed with its kind and new name in
  `k6/sites_533168b7.txt` §A) follow note §5.2's rule: a literal kind becomes the new name; a variable kind dispatches
  through a dict. Of these, 34 pass the kind as a variable.
- **The new tests of note §5.1.** They are described, not written.

The note says both plainly; a builder should start from them.

**Are the parts and their order right? Yes.** A is additive (verified: nothing that ran changes); T converts the call
forms on A's library, with the examples' and pages' call lines; R is the end state.

What each part's review should check first:
- **A:**
  - `k6_today.py compare` base against A (359 bitwise; the old rows unchanged);
  - `battery.py inprocess`;
  - the suite's tally: the new nodes, plus the two pinned-list nodes only.
- **T:**
  - the nodes and subtest labels against A;
  - a per-test witness of the values at the K6 functions, before and after (K4's and K5's `r2_witness` is the
    model). The battery does not cover the tests' own values, and the risk is a dict dispatch keyed to the wrong
    kind. Most such slips would raise, since the faces refuse the other kind's container, but a witness settles it;
  - the 34 variable-kind sites read by hand;
  - `k6_scan.py` finding no old name in tests, examples or pages;
  - the six examples' output.
- **R:**
  - `refusals.py` 149 of 149;
  - `k6_member.py`, and `member_arity.py` (in `scratchpad/k6_reviewer/`; worth copying into `reviewer_tools/`);
  - `k6_today.py compare` base against R;
  - the compat run's 21 red nodes being exactly the note's R table;
  - n1 and n2;
  - the gate, the slow tier serially, the floor environment.

## 4. What I ran

On remade A and R prototypes:
- my `k6_today.py` (record and compare);
- `member_arity.py`;
- an `ast` walk for pairings;
- `grep`s for stale texts;
- the designer's `refusals.py` and `battery.py inprocess`.

No suite; nothing left running.
