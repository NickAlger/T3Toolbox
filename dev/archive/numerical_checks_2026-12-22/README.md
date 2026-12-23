# U13. Gauges, closeness and tolerances

**Purpose.** One answer, class by class, to what "equal", "close" and "gauged" mean, and how a tolerance is chosen
(today by "is it jax" rather than by dtype): the numerical checks of `CLAUDE.md` "Errors and checks". Includes the
`allclose` audit the maintainer asked for on 2026-12-11.

**Words.** A **gauge** is the choice of representative among the coordinates that give one tangent vector; **gauged**
coordinates satisfy the gauge conditions (`docs/numerical_contracts.md`).

**Kind of session.** A planning session with the maintainer (a design table), then independent work. **Size:**
medium. **Depends on:** better after U2.

## Where it stands, 2026-12-22

Run again against the code. **Settled by the redesign or by U2's audit:** 2, 3 (tolerance by precision), 8 (`inner` gauges, so mirrored and mixed gauges give the
right value; `allclose` of tangents compares vectors), 11 (single precision is kept), 13 (complex cores, out of scope). **Built or decided with the maintainer, 2026-12-22:**

| Item | Outcome |
|---|---|
| 1 | `allclose` compares what an object represents. A base point is a point with its frame, so two frames of one point differ; `p.to_t3()` for the points alone |
| 6 | `frames_equal` takes frames |
| U18's 18 | `allclose` was `False` for a left- and a right-orthogonal form of one tensor of norm `1e8`: fixed by spreading the scale evenly over the cores first (`t3_even_out`). `(x - y).norm()` keeps the weakness, documented |
| 4, 7, 10 | As they are: `x == x` is `True` by identity; `to_numpy` keeps the precision; the orthogonalizing methods stay on the class |
| 9 | To U16, with a number: one tangent in two coordinates has weighted norms 37307 and 160555 |

**Larger than first measured:** in float32, `(z - s).norm()` for a correct `z` (the T3-SVD of `s = x + y`) is off by `1e-4` of the norm at 4 modes, `1e-2` at 6 and `1e-1` at 7; evened out first, by
`4e-6`. `allclose` is right; `-` followed by `norm` is not, and jax computes in float32 by default. Whether `-` or `norm` should even out too is open again.

**Open:** 5 (the `U` store under `jit` against eager), 12 (one line of docs), 14 (guarded since). Small; for whoever is next here.

## Items

Sources: `SR` = `dev/archive/simplification_surveys_2026-12-08/README.md`; `LF` =
`dev/archive/howdoi_pages_2026-12-05/LIBRARY_FINDINGS.md`; `08`, `09` = files of `dev/archive/refactor_notes_2026-12-20/`.

| # | What | Came from | Checked | Kind |
|---|---|---|---|---|
| 1 | The `allclose` audit: does `allclose` compare arrays or the represented object, and consistently? Settled by the redesign for frames, tangents and cotangents; a base point's open (in `carried_over.md`) | SR, last section (asked 2026-12-11) | not started | I then D |
| 2 | Default tolerances follow "is it jax" rather than dtype (`safety.py` 27-32, 149-155); float32 numpy frames refused by safe-mode preconditions; float32 roundoff grows with `d` (LF C, #54, S18) | LF; 08 §1 | #54 ran; read | D |
| 3 | `is_orthogonal` / `is_gauged` keep a fixed `atol=1e-9` (LF #93) | LF | ran | D |
| 4 | `x == x` is `True` by identity while `x == y` raises (LF #113) | LF | ran | D |
| 5 | The uniform orthogonal representation's `U` store differs between `jit` and eager (LF S7) | LF | no | I |
| 6 | `safety.frames_equal` takes `.data` and raises on frame objects (LF #22; marked high priority 2026-12-04) | LF | ran | F/D |
| 7 | `x.to_jax().to_numpy()` stays float32 (LF #49) | LF | ran | D |
| 8 | Gauges (09 A24, in `carried_over.md`): mirrored-gauge vectors refused though correct; mixed gauges wrong silently; weighted metrics check no gauge; a possible "centre-k" gauge check | 09 A24 | no | D |
| 9 | Weighted metrics do not gauge (LF #119) | LF | no | D |
| 10 | Ten gauge-moving methods on the tensor class: carry or drop (S11, fourth case) | SR S11 | no | D |
| 11 | float32 end to end (a patch exists for pre-refactor code) | 08 §5d | no | D then B |
| 12 | The local model's same-frame guard is partly structural now (compared in every mode and under `jit`), while `docs/numerical_contracts.md` and the catalog call it numerical (04 §6 item 11) | `dev/archive/refactor_notes_2026-12-20/04_DESIGN_data_space_and_packing.md` §6 | no | D/Doc |
| 13 | **Complex cores give a wrong `norm()`, silently**: 881 by orthogonalization, 350 without, true 1103, on one random T3 (2026-12-21; an earlier note said not reproduced). `inner` is the bilinear form, with no conjugation; `t3svd` and `+` are right. The maintainer, 2026-12-21: leave it alone; it is "like nan in the padding; if the user puts complex numbers in, we make no guarantee of correctness" | U4 | ran | closed |
| 14 | A float32 SVD in a padded-frame test once failed to converge under test mode; not seen again (LF of the matcher arc) | U4 | no | I |

## Read first

`CLAUDE.md` "Errors and checks"; `docs/numerical_contracts.md`; `docs/contributor/numerical_contract_catalog.md`;
`t3toolbox/safety.py`; `carried_over.md`.

## Seen, and not looked into further

- **numpy's float32 SVD raised `LinAlgError` ("SVD did not converge") once, on CI** (2026-12-22, commit `be0932e2e`,
  `tests/backend/test_augmented_frame.py::TestStepInvariances::test_float32`, `s=100`), inside `linalg.pinned_leading_columns`. The test's
  inputs are fixed and its code had not changed; it passes locally and passed on CI before. The matrices are finite and at most 45 x 1
  or 15 x 4, and 252,000 copies perturbed by a rounding error or two all converged locally, so it looks like the LAPACK of that
  processor. `fv_operations._per_stack_element_if_the_svd_fails` guards one caller against the same error; since the
  same day `linalg._svd` takes the SVD in double precision where the single precision one fails (it failed again on CI, numpy < 2, three cases of that test).

## Questions for the maintainer that belong here

1. Whether a base point's `allclose` compares the point in any gauge (item 1); tolerances by dtype (item 2).
