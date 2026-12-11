# K3 part A, the texts: response to round 1

Part A's implementer, 2026-12-01 night. Answers `K3_partA_TEXTS_REVIEW_r1.md` with the orchestrator's rulings
(decision 102 and its message). Revised: `k3/prose_edits.md` (revision 3), `K3_DESIGN_NOTE.md` (revision 3),
`K3_partA_PLAN.md` (revision 3), `k3/protoA.py` (extended; rebuilt and rerun: the drafted doctests 10 blocks, 133
examples, 0 failed; the battery 315 records, 0 differ; the attack recorded in `k3/attackA_records.txt`). New tool:
`k3/partA_sigs.py` (generates prose §3's signatures from the tree; every line within 120 columns, asserted).

## Should fix

| finding | answer | where |
|---|---|---|
| S1 (README) | Accepted. `README.md:74` becomes `x.entries((3, 1, 2))`, the comment column kept. Scan of every file outside `docs/` that shows an `entries(` call (`*.md`, `*.rst`, `*.toml`, `*.cfg`, `*.txt`; the package's long description is `README.md`; no `examples/README` exists): `README.md:74` only (`CHANGELOG.md` is the released record, unchanged). The build's index scan covers `README.md` | prose §6; plan §1 step 3, §4 |
| S2 (R3 unreachable) | Accepted, designed so that nothing converts twice: `_index_member` returns the member as one array (itself if an array, else read by the array module of its leaves), `_require_index_members` returns the tuple of them (D23). Every path checks container and count, calls the reader first and uses its return; `take` gathers the returned members. K2's callers brought to it (`check_index` ignores the return, `_check_data` reads `W` off the first member, `pack_index` stacks the return). The reference, which may not import the reader, converts each member in a `try` and gives its own words (row D2b). Measured on `protoA`: an uneven nested list gives R3's words with each prefix through `t3_entries`, `tv_entries_transpose`, `dense_entries`, the ambient transpose, `index_to_one_hot`, the batch, and D2b's through the reference. Test rows added | prose §0 (R3, D2b), §5.4 (c); note §3.3 to §3.6, D23; plan §2 |
| S3 (signatures) | Accepted. Prose §3 rewritten: all 20 public signatures that take a ragged index written out as they will stand (generated from the tree with only the index lines changed), the long exact type wrapped one name a line under its bracket, the comment in its group's column continued under its first line; three signatures (`t3_entries_ambient_transpose`, `dense_entries`, `index_to_one_hot`) move their whole comment column one place right, said at each. The engine's `sample`, `_read_setting`'s and `_check_stacks`' (groups of their own), `w_one_hot_step`'s, the two private readers' and the batch's fields written out too | prose §3 |
| S4 (bool packed index) | Ruled; done. `_uniform_index` reads the dtype first and refuses one not an integer, or bool (row R1u, R1's words; only the dtype is read, so it holds under `jit`). Measured on `protoA`: your case (a bool `(d,)+W` index through `prepare_batch` and the oracle), `ut3_entries` with a bool and with a float index: each refused. Whether the suite hands the uniform engine a non-integer index today: **none by scan** (no test makes an index of bool or float dtype; no uniform entries call with anything but an index variable); **not measured by run**: my instrumented run of the uniform test files was refused by the permission system while part T had the machine. The build's run with R1u in place is the measurement, and a red node there is a stop (plan §5) | prose §0, §5.1 (c'); note §3.8, D24; plan §2, §5 |
| S5 (one type) | Ruled; done: `typ.Sequence[typ.Union[NDArray, numbers.Integral, typ.Sequence]]` everywhere K3 writes a ragged index (public signatures, the reader, `pack_index`, `check_index` and the entries data checkers, the batch's and the engine's `sample` in a union with the packed array). `numbers.Integral` holds for numpy's `int8`, `int32`, `int64`, `uint16`, `intp` on numpy 2.4.6 / Python 3.11 and numpy 1.22.4 / Python 3.9 (measured); a Python `bool` is an `Integral` and is refused at run time, `np.bool_` is not and is refused too: the note says so, the comment says "not bool". Where the members are already arrays (after the reader) the exact type is `typ.Union[typ.Sequence[NDArray], NDArray]` | prose §3; note §3.1, D25, §10 |
| S6 (`See Also`) | Ruled; done: the module paragraph kept (worded so that it promises a twin only to a function that takes a point or a frame), and each of the 18 faces names its twin under `See Also`, the same description in all; the faces test checks the parsed section against the twin derived from `__all__`; Sphinx `-W` resolves the names | prose §5.5 (a), §5.6 (a), (a'); note D20; plan §2 |
| S7 (row names) | Accepted: both parentheses deleted; no `text` block of the prose names a row, a finding or a decision (checked by a scan of the blocks) | prose §5.4 (c), §5.7 (d) |

## Minor

| finding | answer |
|---|---|
| M1 | Accepted: A4 is `index_to_one_hot: the index has one member per mode, len(shape) = <d>; got <n>` (A6's words); revision 1's A4 row marked superseded |
| M2 | Accepted: E1 and E2 write `<d>`, the number (the engine knows `d` there); `protoA` too |
| M3 | Accepted: "a tuple of integer arrays is the object `np.nonzero` returns and `dense[index]` reads" (§5.5 (a)); §5.3 (e) "(a tuple of them is numpy's multi-index)" |
| M4 | Accepted with S6: "every function here that takes a point or a frame" in the three module paragraphs |
| M5 | Accepted: "a member is or holds a jax array (a traced one, or a list of traced scalars, included)" |
| M6 | Accepted: the module docstring and the `sample` parameter say the uniform index may come packed or ragged (read as one array there); no slice named |
| M7 | Accepted: the index is refused because one array is not numpy's multi-index (no guessing), the vectors because the widths are lost |
| M8 | Accepted: `:1077`'s comment becomes `# the grid points, len=d (ragged) or (d,)+W (uniform): no jets` (§5.1 (c)) |
| M9 | Accepted: `_data_space_arrays.value` stays `typ.Any` (revision 1's list corrected) |
| M10 | Accepted: E5 reads "the held <name> (the c of a transpose, the r of a Hessian) is a tuple or a list of <d> arrays ..." |
| M11 | Accepted: step 3 says which refusals land there (C3 at the frontend, C2 in the batch) |
| M12 | Accepted: the old-form test pins the array form's numbers with `TestTheTranslation`'s tolerance; bitwise stays the battery's |
| M13 | Accepted: A8 carries the prefix "the dense reference: " as A7 does |

## The open points, and D21

P1 to P3 ruled yes: rows A7, A8 (A7 covers `y` and the full weight; `w_tilde` is not read through `_modes_of_data`,
so the row no longer names it), B0, and `pack_index` stacking the reader's return. P1's five subtests are in the
plan's §3 as EXPECT rows, the two "a mode axis of 1" rows becoming container rows. D21: one sentence added to
`dense_entries`' `T` parameter (prose §7).

## Part T's correction (the orchestrator's message)

Today's library does not take a traced tuple index under `jit` (the engine, `index_to_one_hot`, `_as_index`). The
plan's order is unchanged (callers first, refusers last), and now states per step what it can turn green and what is
expected red: the batch paths and the shared `pack_batch` batches in step 3, the `jit` nodes, the refusal and
exception-change rows, `test_uniform_supercores` and `TestTheTranslation` in step 4, `TestCheckers` in step 5. The
note's §7.1 carries the correction.
