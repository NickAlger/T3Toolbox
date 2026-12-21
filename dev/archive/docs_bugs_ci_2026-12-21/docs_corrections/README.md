# U3. Docs that are false today, and the how-do-I guard

**Purpose.** Remove statements in `docs/` and in docstrings that are false of today's code, since readers and agents
plan from them; and get the how-do-I pages' guard (`check_howdoi.py`, which runs each page's code and compares the
printed output) running in CI. Only corrections: no new prose, no page rewrites (those are U22, the release docs), and
not the fitting page (rewritten in U1). The maintainer agreed on 2026-12-20 that these corrections are done now, as their own unit;
the cost is that a few pages U22 rewrites later are touched twice.

**Kind of session.** Independent work through a list. **Size:** medium. **Depends on:** nothing. Item 3 may wait on
the sampling-variable grammar going public (U22).

## Items

Sources: `M/` = `dev/archive/matcher_arc_2026-12-20/`; `LF` = `dev/archive/howdoi_pages_2026-12-05/LIBRARY_FINDINGS.md`;
`08` = `dev/archive/refactor_notes_2026-12-20/08_ROADMAP.md`; old HANDOFF = `dev/archive/handoff_2026-12-20_pre-reorganisation.md`.
Checked against the code of 2026-12-20 (**ran**, **read**, **grep**, **no**).

| # | What | Came from | Checked | Kind |
|---|---|---|---|---|
| 1 | The `sum_over_probes` story (an old flag and its default): `docs/batching_and_stacking.md` (86, 155, §11 435-452), `docs/transposes.md` (8, 71, 95, 105, 159-170), `docs/user_guide.rst:227`. The code has `sum_over_samples` | `M/STATUS.md` top | grep | Doc |
| 2 | Glossary names not in the code: `chunk_size`, `estimate_chunk_size`, `entries_derivatives`, `val_data`, `val_sample`, `from_ut3`, `down_tt_cores`, `_shift_up`; the dense `_trs` twins (near line 480) | `M/STATUS.md`; old HANDOFF | grep | Doc |
| 3 | `docs/entries_apply_probe.md` §8, the paper-to-code map (line 409), and near 332 (the removed `*_derivatives` methods); `docs/numerical_contracts.md` near 141 | `M/STATUS.md`; old HANDOFF | grep (content not re-read) | Doc |
| 4 | `backend/algebra/t3_svd.py` 496-507: the docstring writes `typ.` | `M/STATUS.md` | read | Doc |
| 5 | Stale docstrings: `ut3_linalg.py` 386-389 (says there is no `ut3_norm` twin; cites a ledger entry that does not exist); `ValueHashedMasks` says "np.array_equal" (`common.py` 579, 637); `ValueHashedFields` says "call from `__post_init__`" and "sampling kind" (666, 704); `contractions.py:70` says everything routes through `_grouped_einsum`; `utv_operations.py:265` says the boundary mask slots are "ones"; a comment in `probing.py` on `sum_over_samples` says what the docstring should | old HANDOFF "Noticed" | read | Doc |
| 6 | Docstrings say masks are "canonically a prefix" (`uniform_tucker_tensor_train.py:413`, `uniform_tangent_vectors.py:59`) (LF S16) | LF | grep | Doc |
| 7 | The glossary's "jet" is order-stacked derivatives; the code's jets are Taylor coefficients (LF #28) | LF | read glossary 487 | Doc |
| 8 | `t3svd`'s docstring says the zero tail is dropped; the call with no arguments keeps it (LF #10) | LF | ran | Doc |
| 9 | `docs/t3svd_minimal_ranks.md` (about 46-50, 122) claims results with a tolerance are minimal; 6 of 60 runs are not. Marked high priority by the maintainer on 2026-12-04 (LF #12a) | LF | ran | Doc |
| 10 | Frontend and backend `t3svd` argument order; stale See Also lines (LF #78, #79) | LF | partly read | Doc |
| 11 | `docs/numerical_contracts.md` lists a uniform `resize(sharing=)` that does not exist (LF #96) | LF | ran | Doc |
| 12 | Behaviours to check the docs state: `resize` truncates by slicing (#65); `continuation_ranks` with a large `tau` (#66); a transposed square factor (#76); tensor-ring cores (#77); a ragged-to-uniform tangent not addable to one drawn at the uniform frame (#19) | LF | #65 ran, others no | Doc |
| 13 | Docs and docstrings that model weights computed at the wrong gauge or on unrounded cores (LF #87, #89, #91) | LF | no (`docs/weighting.md` changed since) | Doc |
| 14 | "garbage" and "junk" both used for padding (about two dozen lines of `docs/`; `CLAUDE.md` says junk); "bit for bit" on about ten contributor pages as a property of the code (the maintainer, firm: bitwise comparison is not required of numerical code) | old HANDOFF "Stale text in docs" | no | Doc |
| 15 | Ledger entries owed in `docs/contributor/deferred_and_rejected.md`: Riemannian Adam; ambient transposes with jets (a deliberate gap); fast algorithms for several jet variables | 08 §5c item 7, §5g item 50 | no | Doc |
| 16 | Run the guard in CI: copy `howdoi_wiring/test_howdoi.py` (this folder) into `tests/` (at least one CI leg needs jax, scipy and optax). Then re-run the guard: the matcher arc rewrote messages that `docs/howdoi/errors.md` quotes; and check whether the stopgap passages for findings A and B are still on the pages (in `carried_over.md`; two readings of 2026-12-20 disagreed) | `howdoi_wiring/README.md` steps 6-8 | read: nothing runs it | B |
| 17 | Link `howdoi/index` from `docs/index.rst`, drop its `orphan` mark, a front-page teaser, a README section (the README's only after the pages are on `main`) | `howdoi_wiring/README.md` steps 1, 2 | read | Doc |
| 18 | Padded-frame completion ignores `np.random` (docs) (LF #61); `padded` now has a `seed` | LF | no | Doc |

## Records not to plan from

- `howdoi_wiring/README.md` gives reasons for not applying its steps (a separate session that could not touch the
  refactor's files) that no longer hold; the steps themselves are owed. Its companion note for the refactor's handoff
  is archived in `dev/archive/howdoi_pages_2026-12-05/wiring/`.
- The how-do-I README's order ("after Part 1, before the matcher arc") no longer holds.

## Read first

`howdoi_wiring/README.md`; `docs/contributor/howdoi_pages.md`; `docs/howdoi/index.md`; `carried_over.md`.

## Questions for the maintainer

None expected; a statement whose truth is unclear goes to the unit of its area.
