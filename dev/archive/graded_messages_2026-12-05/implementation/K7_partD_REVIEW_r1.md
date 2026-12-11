SIGN OFF. No blocking or should-fix finding. One minor finding (two docstring sentences that part D makes inexact; I recommend the builder's one-line fix as a last step) and one observation.

# K7 part D: review, round 1

The build reviewer (Claude), 2026-12-05. Under review: the uncommitted diff on `k7-wip` against `HEAD` (12 files: 6
under `t3toolbox/`, 6 under `tests/`), with `K7_partD_HANDOVER.md`, decision 182 and the steps `stepD1` to `stepD11`.
Plan: `k7/BUILD_REVIEWER_PLAN.md`. My tools: `k7/reviewer_tools/b_*`.

Scratch: `scratchpad/k7_build_reviewer/`. Its trees:
- `F/` is the working tree frozen at 07:04 CT (`b_snap.sh`);
- `R/` is the remake from the steps;
- `base/` = `git archive f832a93a`;
- `lib/` = base + `proto_lib.py`.

**Reproduction.** `BASE=f832a93a remake.sh D1 ... D11` gives `F/`'s `t3toolbox/`, `tests/`, `docs/` and `examples/`
exactly (`diff -rq`). The only exceptions are the other session's `docs/contributor/howdoi_pages.md` and `docs/make.bat`'s
line ends.

The built library against `lib/` differs only where the handover says:
- the prose-only texts;
- E7's ending and the E8/E9 fixes;
- D11: the shapes-first guard, and the reader's number check with its `order`.

## 1. The suite and the tally

The suite ran on `F/` (`-v -n 2`, single run). **2,066 passed, 7 skipped, 1 xfailed, 96,054 subtests, 0 failed
(34:50)**: the builder's counts.

The tally (`k3/reviewer_tools/r2_tally.py`) against K6 part R's log, `k6/partR_suite_v.log.gz`:
- 2,052 nodes SAME, 0 OUTCOME, 0 RELABELLED, 0 CASES-DIFFER.
- **NEW 20:** the 7 guard tests, the hostile-fix test of C3/C8/C4c, the 5 tests of `TestASampleMemberThatIsNotAnArray`,
  the E8/E9 widths test, the two F1-F4 tests and the 4 `TestTheCarriedCases` tests. All of them are on my plan's list.
- **GONE 1:** `test_a_store_given_as_a_sequence_of_cores`, replaced knowingly (note §5).
- **MORE 1:** `TestTheRaggedOnlyHelpers::test_every_refusal_with_its_words_and_its_fix`, 129 to 163 subtests (the 34
  F5/F5b/F5c rows).
- **FEWER 1:** `TestTheCarriedRefusals::test_every_refusal_with_its_words_and_its_fix`, 35 to 34 subtests.

**The dropped C3 row, checked.** Before K7 there were two C3 rows with the same call and the same words:
- one ran the fix `.array` (against the call on the packed array);
- one, "the ragged fix", ran `.unpack()` (against the call on the ragged data).

The new words name `.unpack()` only. The kept row now runs `.unpack()` against the ragged call, so the dropped row
duplicates it exactly. What is lost is the `.array` fix assertion, which the design withdraws on purpose (S4: on a
hostile object `.array` is not a fix).

**The fold** (`b_fold.py`, base against `R/`, the 6 changed test files): every assertion of the base has a verbatim
match, except two cases, both by design:
- `test_pickle`'s `assertTrue(p.corewise_equal(q))`: it is now asserted on finite junk, and with `nan` in the padding
  it is asserted `False`, which is the docstring's rule;
- the two assertions of the replaced K5 test, which pinned that the store was not yet refused.

## 2. Bar 1: the guard

`b_guard.py` covers, on base and on the built tree:
- both uniform geometries, with the Gauss-Newton and the exact model;
- the 7 trial-tangent operations, plus the 2 curvature ones on the exact model;
- 9 trial frames, in safe, unsafe and `jit` mode;
- the ragged guard.

That is 834 rows. On the built tree:
- **Padding junk, a value copy, a `K = (2,)` stack at the junk frame:** accepted in every mode, with the values of the
  model's own frame (`array_equal`; `jit` compared with `jit`). The one exception is the corewise `retract`, which
  passes the junk through: the known gap G-2.
- **A moved real slot:** refused in safe mode only, with the numerical words.
- **Other rank masks** (built under `unsafe()`) and **other mode sizes:** refused in safe mode, unsafe mode and `jit`,
  with the designed words.
- **Padded wider:** "different core shapes" in all three modes, identical to base (decision 182 q1; with D1 alone it
  was "other rank masks").
- **The ragged rows** (MANIFOLD, COREWISE) and a ragged tangent given to a uniform model: identical to base.
- `inf`/`nan` in a frame's padding is outside the users' contract for cores. It is refused in safe mode as "a different
  frame": the frames are masked by a product, so the padding gives `nan`. Recorded, not a finding.

**Cost**, on a quiet machine, `gn_hessian` per call (base / built):
- at its own frame: 5.61 / 5.57 ms;
- at a value copy: 5.97 / 5.92 ms;
- the guard alone at its own frame: 0.0004 / 0.071 ms (see o1).

The designer's `g1_check.py` and the round-2 reviewer's `r2_partD.py` on `R/` give their records' verdicts. The
guard's tests: the 7 tests of `TestTheUniformSameFrameGuard` (read in full).
- The junk lands in the padding only.
- The structural refusal is isolated by its words: in safe mode the numerical compare would also refuse.
- They cover `gn_hessian`, `evaluate` and `retract`, in all three modes.

## 3. Bar 2: every refusal is the table's

`b_refusals.py` on `R/`: 388 rows. The expected words are written from `k7/prose_edits.md` §0, and the whole message
is compared. **343 OK and 38 fixes run, 0 differ.**
- **F1 to F4:** 9 readers (the engine, the twin, `frame_shape`, `frame_stack_shape`, `frame_padded_width`, the
  oracle's `f` and sums-only query, the geometries' `_require_frame_form`, the frontend `_frontend_frame`). Every
  store (`U`, `L`, `R`; `G`), with five wrong containers each.
- **F5, F5b, F5c:** all six faces, `apply_rescale_direction` included; five non-members and three numbers each.
- **F6:** 7 routes, the sums-only query included.
- **E7:** both layouts, and an apply `Jp`.
- **E8:** on a frame padded `rL=3, rR=5`. **E9:** on a point padded `7/4/4`.
- **C3, C4c, C8.**
- **The fixes, each run to its end with no second refusal:**
  - `np.stack` and `tuple(...)`: bitwise;
  - the four whole-frame and whole-point converters: within 1e-12 of the other layer;
  - E8 and E9 with the named widths: within 1e-12 of the ragged call;
  - the member fixes: bitwise.
- **Under `jax.jit`:** traced stores on both layouts, a traced ragged sample in the engine and in the sums-only
  query, and the six rescalings traced: all run.

**D11's number check** (a script of mine, base against built):
- At `order` in `{(), (1,), (2,)}` and `W` in `{(6,), ()}`, with a number or a 0-d array at `w[0]` or `w[1]`, the
  engine's message is identical to base's.
- The oracle's sums-only query now gives the same message (on base it ran).
- Members of one axis at `W = ()` run on both routes.
- The added `order` argument: the engine passes its own `order`, after `_closure_facts` has read it. The oracle passes
  `batch.order`, which the backend batch has read with `contractions._read_order` at construction.

## 4. Bar 3: nothing refused beyond the note

`b_sweep.py`: 1,396 malformed calls, compared as base → prototype → built.
- **Base against the prototype:** 506 rows change. None goes from refused to running. The 320 that go from running to
  refused are all inside F1 to F6's rules:
  - lists or tuples of padded slices as uniform stores;
  - object arrays, generators and `map`s as ragged stores, by the rule "a tuple or a list" (decision 182 q3's list for
    P19 states it so);
  - array-likes, `None` and numbers as members on the rescalings and the sums-only query.
- **The prototype against the built tree:** 44 rows change, all D11's: a number (Python, numpy, `Fraction`, `Decimal`,
  `bool`, `complex`) or a 0-d array through the oracle's sums-only query, from running to `ValueError`. This is ruled
  (decision 182 q2) and in the handover's §5.

## 5. Bar 4: no value moved

Every comparison is bitwise:
- `k5/reviewer_tools/k5_values.py` (the uniform surface: the engine, the 19 twins, the oracle, the unscaling), base
  against built: **550 of 550 BITWISE**;
- `k6/reviewer_tools/k6_today.py record`: **384 of 384 arrays byte-equal**; the text differs only in C3's and C8's words;
- the builder's `k7/battery_D.py`, rerun by me (`save` on base, `compare` on `R/`): **5,657 cases, 0 differ**;
- `b_guard.py`'s accepted rows and `b_refusals.py`'s fixes (above).

## 6. Bar 5: the tests able to fail

`b_mutants_D.py`: 28 mutants on copies of `R/`, every edit asserted to apply exactly once, each run against the class
the handover names. **All 28 killed**:

| mutant | killed by | failing reports |
|---|---|---|
| the guard unmasked / one side masked / reading the model's frame twice | `TestTheUniformSameFrameGuard` | 1 / 1 / 4 |
| the guard without the mask compare / without the size compare | same | 7 / 1 |
| the structural compare in safe mode only | same | 5 |
| D11: the compare also when the shapes differ | same | 3 |
| `frame_form` without the uniform check / the ragged check / checking `U` or `G` only | `test_F1_to_F4_...` | 24 / 20 / 16 |
| the frontend rescalings' member check; each backend face's (×4); the number check | `TestTheRaggedOnlyHelpers` | 8; 6 each; 6 |
| F6 gone / F6 on the entries index too / D11's number check gone | `TestASampleMemberThatIsNotAnArray` | 39 / 1 / 4 |
| X12, the TT widths read off the other store / `_masked` without `dtype=bool` | `TestTheCarriedCases` | 1 / 1 |
| C3, C8, C4c old words | `TestTheCarriedRefusals` | 1 / 3 / 1 |
| E7 old words; E8/E9 without the widths; E8's `rL`/`rR` swapped; `nD`/`nU` swapped | the E6/E7 and E8/E9 tests | 3; 5; 2; 2 |

The mutants are mine, written before the build, plus D11's two. They agree with the builder's 24.

## 7. Bar 6: texts, surface, docstrings

- **The handover's §5 list for P19** is complete against my diff:
  - G-1's two halves, plus the wider frame's unchanged words;
  - F1 to F6 and D11 as new refusals, each stated by its rule;
  - E7, E8, E9, C3, C4c, C8, old and new.
- **`r4_static.py`**, base against built:
  - no `__all__` change;
  - one import edge, `fitting -> backend.ufv_masking` (prose §1.4);
  - one `typ.Any`, `jets._require_sample_members`' sample (prose §4).
- **Module doctests** of the six changed modules: 65 passed.
- **G-3's two sentences** are true:
  - `affine_jet` is elementwise;
  - `data_metric`'s product is `gamma * bw² * fw² * r`, and the frontend batch's metric selects with the mode sizes.
- **`corewise_equal` with `nan` in the padding:** `False` against itself (run), as the docstring now says.
- **The floor** (`tttt`: numpy 1.22.4, jax 0.4.30), the three new test classes: 16 passed. The builder ran the six
  files.

## 8. Findings

**m1 (minor; the builder's question): two sentences in `t3toolbox/fitting.py` call the same-frame guard numerical
and skipped under `unsafe()` / a trace.**
- Where: the module docstring (`:23-24`, "a step at a different frame raises the numerical same-frame guard (skipped
  under ``safety.unsafe()`` / a jax trace)") and `LocalModel`'s class docstring (`:823-824`, "the same-frame guard,
  numerical, skipped under ``safety.unsafe()`` and a jax trace").
- Part D makes other rank masks and other mode sizes a refusal in every mode (other core shapes already were). A user
  who reads "skipped under `unsafe()`" may count on `unsafe()` to pass a tangent at other masks, and part D refuses it.
- Both are rendered API texts. **Yes, change them in K7**, as the last small step: for example "... raises the
  same-frame guard: other core shapes, mode sizes or rank masks always (structural), other values in safe mode only
  (numerical, skipped under ``safety.unsafe()`` / a jax trace)". Use the same words in both places.

**o1 (observation, no change asked):** `_require_at_frame` masks both frames before the `is` fast path, so the masked
arrays go unused when `p.frame is frame`.
- Measured: 0.07 ms per call, about 1% of a `gn_hessian`; the design's prototype does the same.
- Moving the two masking calls under `if p.frame is not frame` would remove it. It is not worth a round.

## 9. Verdict and what follows

**Part D can be committed as it stands** (with m1's one-line text if the orchestrator takes it), and **part ABC built on
it**:
- the registry's G-1 rows need part D's guard;
- part D changes no file that part ABC's steps edit, except `test_sampling_uniform.py`, whose new class sits apart
  from `UniformCase` and `TestKpAtTTSlack`, as the handover's §7 says.

## 10. What I ran

All runs were one at a time, the suite alone as the heavy run:
- the suite on `F/` (34:50);
- the remake and its diff;
- `b_guard.py` on `R/` (and its base record);
- `b_refusals.py` and `b_sweep.py` on `R/`;
- a D11 probe of my own;
- `k5_values.py`, `k6_today.py` and `battery_D.py` (base against built);
- 28 mutants;
- `b_fold.py`;
- `r4_static.py`;
- the module doctests;
- the designer's four evidence scripts and `r2_partD.py`;
- the cost on a quiet machine;
- the floor classes.

Not rerun (the builder's records stand): the docs steps on a copy, the slow tier, the examples. Part D touches no page
or example, and only adds `TestTheCarriedCases` to the slow tier's files. Nothing is left running.
