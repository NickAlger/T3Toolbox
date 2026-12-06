# K1 part 3: the prose, for review

The fifth implementer (Claude), 2026-12-01, 02:10 to 03:00 CT, on `k1-wip` with part 2 built and not committed. No file
under `t3toolbox/`, `tests/`, `docs/` or `examples/` was changed. The texts are `k1/prose_edits.md` §2 (2.0 to 2.9),
plus additions to §5 and §7 for parts 4 and 5.

## What I wrote

- **§2 whole, in full, before and after** against the working tree: `_metric`'s "one place" sentence (2.0); the module
  docstring of `jets`, whole (2.1, its unchanged lines listed by `difflib`); the three metrics (2.2), the four
  converters (2.3), `derivative_block_weight_to_taylor` and the two `prepare_*_derivative_data` (2.4), each with its
  signature in the house form and its docstring; `check_data` (2.5); the other texts of `jets.py` that part 3 changes
  (2.6: `derivatives_to_taylor`, `taylor_to_derivatives`, `prepare_derivative_data`'s last sentence, `__all__`); the
  batch's two texts in `backend/fitting.py` that part 3 makes false (2.7); the red and the test files (2.8); what the
  texts commit the code to (2.9).
- **Every example runs**: the docstrings were run with doctest against a throwaway prototype of part 3's functions
  (`scratchpad/implementer5/proto_jets.py`, built on part 2's private helpers; not the library) and every output in §2
  is that run's, still marked to be pasted from the build's run. Every line of code and docstring is within 120
  columns as it will sit in the file.
- **The mathematics, checked first**: `k1/part3_check_math.py` (dense index loops; all pass): the dual jet is the
  metric then the flip, with the block row of the flipped slot; its pairing is the weighted inner product; the inverse
  divides by `b**2 f**2` at the unflipped slot, the diagonal of `M`; an asymmetric table tells weight-then-flip from
  flip-then-weight; the `k!` goes into the block weight only, once, also beside a full weight chosen in derivatives;
  with no weight the Taylor block weight is the `k!` table; a relative full weight is coordinate-free and the `k!`
  table beside it adds `k!` to slot `k`'s weight. Its check 8 runs the prototype against the loops (probe ragged and
  packed, apply, the derivative functions). Run: `PYTHONPATH=<repo> python k1/part3_check_math.py [<scratch dir>]`.

## What I corrected in the fourth implementer's half, and why

Each section of §2 ends with the list; the ones that would have shipped a false or lost sentence:

1. **Two statements were false on part 3's tree.** "`check_data` ... no backend function calls it ... is now exact;
   it stays" (§2.5): `LeastSquaresBatch.check` calls it since part 0 (the same false sentence was in the module
   docstring's checkers bullet, which the draft also kept). And "A fit weighs it with two weights": the batch has one
   weight until part 4.
2. **The module docstring dropped true things and listed incompletely**: `check_weight` from the checkers (it stays
   until part 4); today's sentences on how the `kind`-taking functions read a probe object; "the functions that still
   take ``kind`` (...)" as a closed list missing three functions that take `kind` until part 5.
3. **Two O3 sentences** (§2.5 and §7) said different things, and both spoke of the batch's full weight, which does not
   exist on part 3's tree. One sentence now, true of part 3; §7's is marked superseded, and part 4 rewrites it.
4. **§2.6's file list**: `tests/test_data_metric.py` "rewritten for the three metrics" would delete the tests of
   `data_metric`, which stays until part 5 (it gains the new tests instead); missing were
   `test_data_metric.py:277`, `test_type_laws.py:188` (`TestTheLawsCatch`), `test_jax_absent.py:197`,
   `test_dispatch.py:724-733`; the predicted new red ("the run says") is now read test by test: I expect none.
5. **The caution about the two weights multiplying** could be read either way; now it says what happens, checked.
6. Smaller: the signatures aligned (the draft left that to the build); "What raises" made exact (the jet shape's two
   errors, the containers' `TypeError`s); the padding precondition includes the full weight's padding; the dtype rule's
   default float; a signed zero (`-0.0`) in the entries example; history ("the M arc's ...") in a public docstring.

## The note's §4.4 and §4.5 against the code

All fits but these, each decided in the prose (the note's numbering of decisions continues as P3-n here):

- **P3-1. `_metric` becomes the one place in part 3** (§2.0, the choice the ruling left to this round): `data_metric`
  is routed through `_metric` (bitwise, dtype included: the fifth reviewer's matrix), `_omega_squared` is deleted with
  its last caller, and the converters' divisor is `_metric` of ones, the diagonal of `M` (bitwise `b*b * f*f`). The note
  §4.5 said only "formed by `_metric`'s rule"; this makes it literal, so no second place squares a weight. The sentence
  names the dense reference, which squares them by its own code on purpose. Consequence: `_weighted_sum`'s
  "the library's one place for it" (part 2) becomes true; it was not on part 2's tree.
- **P3-2. `jets`' own references to the old names point to the new functions in part 3** (`derivatives_to_taylor`,
  `taylor_to_derivatives`, `prepare_derivative_data`'s pointer to the walk-through), and `derivatives_to_taylor:911`
  loses its reference to the removed `jet_to_dual_jet` (which nothing listed). So part 5 only deletes.
- **P3-3. A container of the wrong kind is a `TypeError`** in every new function (a tuple `r` of apply, a probe full
  weight in the other form than `r`'s, a single-array probe jet or data), a shape a `ValueError`: the note's §4
  "`TypeError` for a wrong type", applied uniformly. The engine's `ValueError` for a tuple `y` of apply (part 2) is
  not touched.
- **P3-4. The `k!` table returned with no block weight is a fresh array** (`table * ones((d,) + (1,) * m)`), not
  `broadcast_to`, whose numpy result is read-only: `equalizing_weight`'s docstring tells the user to zero a block in a
  returned weight.
- **P3-5. Its precision is the lowest of `y`'s arrays'**; today's `prepare_derivative_data` reads mode 0 alone (the
  note: "today's rule"). The same wherever the modes share a dtype, which is every input of the suite and the battery.
- **P3-6. Signature groups**: the scale (a type twice as long) is its own group in the metrics, the probe full weight
  in the converters, the probe `validation` in `prepare_probe_derivative_data`; the return lines align with the first
  group. `typ.Any` is left only where a per-mode object has two forms (the probe metric's `r`, full weight and return;
  `check_data`'s `y`, unchanged), each until K2's `PerSite`; the converters and the derivative functions are ragged
  only and fully typed.
- **P3-7. The module docstring names the one-weight functions in a paragraph** ("**The batch's one weight**"), true of
  part 3 (the batch carries one weight, passed to the engine as the full weight), and calls none of them removed. Part
  4 reduces it and part 5 deletes it; both are written into §7 and §5.

## For the orchestrator

1. **The batch's class docstring was due in part 2 and is not in the working tree.** §1.2 says the `y` sentence ("exactly
   `z`'s shape; only its `C` axes may be 1") "arrives in part 2 (the engine)"; `backend/fitting.py:84-89` still says
   `y` may have size-1 `W` axes and a packed edge "(e,)", which the engine has refused since part 2. I wrote it into part
   3 (§2.7, with `check`'s docstring, which part 3 makes false); you may move the first to part 2's fixes instead.
2. **Untrue since part 0, outside part 3's subjects:** `check_sample`'s "This is a checker, not a guarantee: no backend
   function calls it." (the batch's `check` calls it); and `check_weight`'s same sentence. A one-line fix each, as
   §2.5 makes for `check_data`; I did not write them into part 3 without your word.
3. **For part 5 (or P19):** `docs/contributor/signature_style.md` cites `data_metric`'s signature as the exemplar of
   the sampling signatures' comment grammar; it goes in part 5.
4. **Messages the build must keep** (tests read them): `check_data`'s "the data y", "(mode %d) has shape", "of the type
   of z" (`test_oracle_data_space.TestCheckBatch`, `test_dispatch.test_the_checkers_run_under_jit`).

## The orchestrator's rulings on this note (2026-12-01), folded into §2

1. The batch's class sentence and `check`'s docstring stay in part 3 (§2.7, now saying so); the class sentence is
   recorded as stale between parts 2 and 3.
2. `check_sample`'s and `check_weight`'s "no backend function calls it" are fixed in part 3, before and after at the
   end of §2.5. `check_weight`'s "(the engine checks the same rule on entry)" is false too since part 2 (the engine
   reads that weight as the full weight, a stricter rule), so its after says so.
3. `signature_style.md`'s exemplar is part 5's (recorded in §2.9).
4. The messages the tests match on are listed in §2.9 as a constraint on the build.

P3-1 to P3-7 accepted. Conditions: P3-1, `data_metric` bitwise equal to the old tree's, dtype included, on the
battery's rows and on `k1/reviewer_tools/metric_dtype_matrix.py`, shown by the build; P3-5, the one changed dtype (a
ragged `y` whose modes differ in precision) listed in the handover's departures and shown by the battery or a test.
