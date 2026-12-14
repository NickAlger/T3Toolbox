SIGN OFF. No blocking or should-fix finding, and no minor finding. No leak: every row that is not a known gap is bitwise equal between its clean and junk runs. The registry cannot pass vacuously. The helpers are hostile and seeded per test. The page is the prose's text. No library line changed. Two observations follow.

# K7 part ABC: review, round 1

The part ABC reviewer (Claude), 2026-12-05. Under review: the uncommitted part ABC on `k7-wip` over part D's commit
`8293413d` (6 files), with `K7_partABC_HANDOVER.md`, decisions 186 and the steps `ABC1` to `ABC4`. Plan:
`k7/PARTABC_REVIEWER_PLAN.md`. Tools: `k7/reviewer_tools/c_*`. Scratch `scratchpad/k7_partABC_reviewer/`:
- `F/` is the working tree frozen at 10:03 CT (`b_snap.sh`);
- `R/` is the remake: `BASE=8293413d remake.sh ABC1 ... ABC4`;
- `abc/` is my preparation copy (D1 to D11 and ABC1 to ABC3, no ABC4).

**Reproduction.** `R/` gives `F/`'s `t3toolbox/`, `tests/`, `docs/` and `examples/` exactly. The only differences are
`docs/make.bat`'s line ends and the other session's `howdoi_pages.md`. `diff -r` of `F/t3toolbox` against
`git archive 8293413d t3toolbox` is **empty**.

## What I traced

- The probe from the frontend down to the engine: `UniformTuckerTensorTrain.probe` calls `ut3_probe`, which makes one
  `sampling_variables` call.
  - On entry, every floating input is selected by `_masked` (`where`) and every held variable by `_mask_variable`.
  - On exit, every output is selected, the `'w'` echo included.
- The oracle's own sums (`_selected`) and `ut3_unscale_coordinates`.
- `fitting._tangent_at`, `prepare_batch` and `check_given_frame`.
- `ut3_make_masks` and `ut3_apply_masks` (masking by a product).
- The four helpers, `_hostile.py`, the registry, `TestKpAtTTSlack` with its Apply and Entries subclasses, and
  `TestTheTwinsWithJunk`.

## 1. The suite and the tally (bar 4)

The suite ran on `F/` (with ABC4; `-v -n 2`; `c_suite.sh`; `runs/F_v.log.gz`): **2,073 passed, 7 skipped, 1 xfailed,
96,165 subtests, 0 failed (32:48).** That is the builder's run (96,163, before ABC4) plus ABC4's two rows.

The tally (`k3/reviewer_tools/r2_tally.py`) is against part D's reviewed run
(`scratchpad/k7_build_reviewer/runs/F_v.log.gz`):
- **SAME 2,073, NEW 7** (the registry's 7 tests: 27 + 39 + 40 + 5 subtests);
- GONE, OUTCOME, FEWER, MORE and RELABELLED all 0;
- **CASES-DIFFER 1: `TestEquivalence::test_the_maximal_case_of_each_kind`.** The count is the same (103 passed); each
  label gains `junk="'hostile'"`.

**That test, judged:**
- It takes `UniformCase`'s default, now `'hostile'`.
- `junk_like` makes its normal draw whatever the kind (`test_sampling_uniform.py:78-88`), so the real inputs are the
  same as before; only the padding changes from finite junk to `inf`/`-inf`/`nan`.
- It still compares the engine's values with the ragged layer at the maximal stacks.
- It now also proves selection, not a product, on that maximal case. Finite junk there was not stronger in any way,
  because a selecting engine gives the same values on either kind.
- The covering design keeps its explicit finite and hostile runs. Nothing is lost; it tests more.

**`TestTheTwinsWithJunk`** is byte-unchanged (`tests/test_sampling_typed.py` is not in the diff).

**No assertion lost** in the changed test files (`b_fold.py`: `test_sampling_uniform.py` 46 against 46; the helper
modules have none).

**The registry's `Env` restores the global stream.** I seeded `np.random`, built the three Envs, and compared the full
state: the same (`c_rows_crc.py`). Every other node keeps its labels and outcomes.

## 2. The registry cannot pass vacuously (bar 1)

- **No leak** (`c_rows.py` on `F/`): of the 66 rows, the 62 that are not known gaps are bitwise equal between their
  clean and junk runs, finite, and every row compares at least one array. The 4 known rows differ in their padding
  only (their real slots equal, by the harness).
- **The junk lands, checked independently** (`c_landing.py`):
  - I derived the real regions as prefix boxes of the ragged cores' shapes, not with the registry's converter of
    ones; they are equal to the registry's for all 15 inputs;
  - in both junk Envs, every padded slot holds junk of its kind (hostile: `+inf`, `-inf` and `nan` all present, no
    finite slot; finite: nonzero and finite);
  - the real slots are bitwise the clean Env's, and the clean padding is zero;
  - the frontend objects hold the very arrays junked;
  - running every row changes no input.
- **Every row calls what it names** (`c_names.py`): I wrapped a counter around each named target, descriptors kept.
  66 of 66 rows reach it, and a swapped row is caught.
- **The builder's 29 mutant rows on `F/`** (`partABC_registry_mutants.sh`; every edit asserted to apply once): the
  handover's counts, row for row:
  - the 18 door mutants are all killed (from `Vc` 1 to `product` 61);
  - with finite core junk the product mask on `D` survives (0); with non-finite junk it dies (45);
  - a junk writer that writes nothing: 45;
  - each helper's junk off: 3, 1, 1, 1;
  - a new name in `ut3_sampling`: 1; in `utv_sampling`: 2;
  - a stale entry: 1; a known row with a blank reason: 1;
  - `leaves()` empty: 6;
  - the unmutated tree: 0.
- **Mutants of the registry itself, crossed with library mutants** (`c_registry_self.sh` on `F/`). The library mutants:
  - `D` and `exit`;
  - `apply`: `ut3_apply_masks` unmasked, a finite leak downstream of the doors;
  - `phantom`: the point's Tucker masks claim one more rank than its cores hold;
  - `tanpad`: the frontend tangents' padding set to 1.

  The registry mutants:
  - **`self`** (the junk run compared with itself) and **`masks`** (the point's real region read from its own masks)
    still pass on the correct library. But **every library mutant is still killed** under them:
    - under `self`: `D` 45, `exit` 2, `apply` 6 (13 with the registry as built), `phantom` 47, `tanpad` 4;
    - under `masks`: `phantom` 14 (49 as built), everything else unchanged.

    The finiteness check backs up the clean comparison.
  - **`leavestan`** (a tangent output yields no leaves) is now **caught on the correct library**: 8, by ABC4's
    assertion.
  - **`wrongcall`** passes the registry and is caught by `c_names.py`.
  - There is no single point of vacuity.

## 3. The frontend list (bar 2)

I enumerated the uniform frontend classes' public methods (`c_enum.py`). The 36 entries are functions that take
padded objects from the caller.

**ABC4's two rows** (a frame the caller supplies):
- **Both hold:** clean and junk are bitwise equal.
- The `local_model(frame=)` gradient matches the plain model's to 2e-13. Two code paths, as expected.
- `newton_cg(start_frame=)` ends at a point whose dense tensor matches the plain run's to 6e-14 (a different gauge of
  the same tensor).
- **The reuse of `_junked_frame` changes nothing in the existing rows:** all 64 earlier rows' clean and junk outputs
  are byte-identical (crc32) between `abc/` (before ABC4) and `F/`. I matched `newton_cg`'s rows by position after the
  insertion.
- The landing test covers the given frames through the same helper.

**The unlisted candidates hold** (`c_extra_rows.py`, through the registry's own harness):
- the local model's other trial-tangent operations;
- the uniform manifold geometry's `project`, `retract`, `norm` and `inner`;
- `adam` on the manifold.

**What passes the padding through, with the real values equal** (none a leak):
- the corewise `retract` and `mc_sgd`: the known G-2;
- `LeastSquaresBatch.take` and `UT3Tangent.to_ut3`: the backlog's, decision 186.

**The 4 known gaps:** their reason (G-2, the corewise geometry's identity projection and additive retraction) is true,
as measured.

Nothing listed fails to earn its row.

## 4. The helpers (bar 3)

- **Hostile by default:** `junk=True` on the three functions; `UniformCase` defaults to `'hostile'`.
- **No `junk=False` anywhere.** The only opt-outs are the two controls' `junk='finite'`, written at the call
  (`test_sampling_uniform.py:532`, `:546`). They are inherited by the Apply and Entries subclasses: 5 nodes, the same
  arguments as the class's `setUp` (the subclasses change `KIND`, `ORDER` and `F_IN` only).
- **Seeded per test:** `r2_seed_check.sh` on `test_uniform_probing.py` gives 17 of 17 tests the same junk in both
  orders. `b_seed_counter.sh` (a module-global counter) gives 0 of 17.
- **`TestTheHelpersJunk`** has a row per helper and n1's Tucker row.
- **The users** (`c_helper_scan.py`, a static scan) are the handover's table: `_fits.uniform` in 7 backend files and
  `test_dispatch.py`; `_fits.frontend_batch` in `test_fitting.py`, `test_optimizers_frontend.py`, `test_dispatch.py`
  and the oracle sweeps; `UniformCase` in `test_sampling_uniform.py`, `test_contractions_sharding.py` and
  `test_dispatch.py`. Every one is green in the suite, and every node except the one above keeps its labels.

## 5. The page (bar 5)

**The text is the prose's.** Prose §2.1 to §2.3 appear verbatim in `F/`'s page, the one carried dash excepted. ABC4's
sentence ("where the row names its output's padding ... the engine's and the oracle's rows name none") is now true of
the built tests.

**Followed as a contributor** (`c_page_follow.sh` on `F/`):
- a new `ut3_sampling` function with no case: the registry is red, naming it;
- a case of one line, written from the page: green (7 passed, 112 subtests);
- the same function reading its sample's padding: red ("a value differs").

**The docs on a copy** (`R/`, from `8293413d` plus ABC1 to ABC4, `CHANGELOG.md` included): `doctest-pages` PASS (47
files); Sphinx `-W` PASS, 0 warning lines. The html and doctrees are deleted.

## 6. The size (bar 6)

- `test_junk_coverage.py`: 454 lines. `_hostile.py`: 85. The helpers: about 40 lines changed. The page: +57 −6.
- No machinery beyond the design. `case_count()` (3 lines, no caller) is kept as the evidence's size probe; it costs
  nothing.
- `t3toolbox/` is unchanged.

## Other gates

- **The slow tier**, serially on its three files (`T3TOOLBOX_SLOW_TESTS=1`): **85 passed, 28,831 subtests**. That is
  part D's count.
- **The floor** (`tttt`: Python 3.9.19, numpy 1.22.4, jax 0.4.30), single process:
  - `test_junk_coverage.py`: 7 passed;
  - `test_sampling_uniform.py`: 31 passed, 2 skipped;
  - `test_uniform_probing.py`: 35 passed.

## Observations (no change asked)

- **o1.** The `newton_cg(start_frame=)` row ends at a different gauge of the same point than the row without a given
  frame. That is right: the row compares clean against junk under the same given frame.
- **o2.** My `c_names.py` needed `fitting` added as an owner for ABC4's `local_model` row. That was the tool's gap,
  not the test's.

## Can K7 be squashed and pushed as it stands

**Yes**, from part ABC's side: the tree reproduces from the steps, the suite is green with ABC4, and the tally
differs from part D's reviewed run only by design.

Nothing of mine is running.
