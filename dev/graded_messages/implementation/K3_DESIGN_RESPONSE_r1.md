# K3 design, response to round 1

Implementer, 2026-12-01. Answers `K3_DESIGN_REVIEW_r1.md` (the reviewer, R) and `K3_BUILD_NOTES.md` (the builder, Bd),
with the orchestrator's rulings. The note is now revision 1; the prose `k3/prose_edits.md` revision 1 (its §0, the
refusal table, is new); the prototype `k3/proto_edit.py` plus `k3/proto_edit_r1.py`, measured again (note §2.4).

## The reviewer's findings

| finding | answer | where |
|---|---|---|
| **B1** (blocking): nothing on the backend enforces one `W` or a non-bool integer index under D2 | **Accepted** (ruled). `packing._require_index_members` reads the members on every ragged path that takes an index: the engine's ragged entry (after converting each member once), `index_to_one_hot`, `dense_entries`, `t3_entries_ambient_transpose`; the reference's `_setting` states the same rule in its own code, since the measurement showed it may import nothing of the library (its independence is pinned; note §2.4). Decision 95(a) carried out (D13). Rows R1 to R3 in the prose's table; test rows in note §5.1 (members `(7,),(1,),(7,)` and `(1,),(7,),(7,)`, a Python bool, a bool array, a float array, through the forward and the corewise transpose); mutants in §5.3. Checked on the revised prototype: every one of these is refused by the engine and by `dense_entries`, with R1/R2's words | note §3.3, §3.4, §3.5, §3.6, D13 |
| **S1**: the ambient transposes refuse a packed sample with "shape has no mode" | **Accepted**, the fix in `packing.check_vectors` (the form read before `shape`: the smallest sound fix, one line moved in K2's function). K2's rows: those giving a non-sequence with a bad `shape` now meet the `TypeError` first; none of `test_packing.py` is red on the revised prototype (§2.4) | §3.9, D15, row C1 |
| **S2**: the audit of the conversions | **Accepted**: counts of assertions, `subTest`s, literal loop cases, `assertRaises` types and regexes per test, before and after; every changed line under a container normalization, the rest read by hand; every node that hands an array index to the ragged layer (a recording shim), green ones included; the subtest counts in part T's tally | §5.2 |
| **S3**: "the same object" said of a list and a stacked tensor | **Accepted**: said of a tuple and an unstacked tensor, in `x.entries`' parameter text and its doctest lead-in, and in the glossary line | prose §1, §6 |
| **S4** (O3): a held `c` as one array on ragged keeps a `ValueError` | **Accepted** (ruled): `_check_form`'s branch for an indexed variable (ragged only) raises the rule's `TypeError` naming `unpack_vectors` (row E5); the engine's container refusals left to K5 are listed by name | §3.7, D16 |
| **S5**: §3.12's claim on 2026.5.0 wrong; rows missing | **Accepted**: the table rebuilt from runs on `git archive v2026.5.0` (`k3/released_rows.py`, record `k3/released_rows_v2026.5.0.txt`): `t3_probe(ux.data, ...)` raised `too many values to unpack` there; the mirroring is the branch's. Rows added: `x.probe(packed)`; the old call form with a tuple index (the reviewer's run: `AttributeError` in 2026.5.0, runs after K3); the released backend entries functions one by one (their argument orders changed on this branch before K3) | §3.12 |
| M1 | Accepted (same as Bd B6): §3.1 says the batch's `check` calls the checkers | §3.1 |
| M2 | Accepted: `check_vectors`' and the probe data checkers' container messages gain the `unpack_vectors` clause | D15, rows C1, C2 |
| M3 (95(c)) | Accepted: the reference refuses a stacked frame and reads `N_i` as `shape[-1]` | §3.6, D17, row D1 |
| M4 | Accepted: the reference's probe and apply sample refuse one array | §3.6, D17, row A2 |
| M5 | Accepted: mutants for a packed index read the ragged way (at `d >= b`, `len(W) == 1`), the wrong twin (the face test derives `'u' + face`), the member check | §5.1, §5.3 |
| M6 | Accepted: `take`'s docstring says why a drawn index is a tuple and a sample's list stays a list | §3.8 |
| M7 | Accepted: the exact words of every new refusal are in the prose's §0 table now | prose §0 |
| M8 | Noted: the scan's 214 and your 484 count differently; the run is the list. Your two green nodes are in §5.2's coverage item | §5.2 |

## The builder's findings

| finding | answer |
|---|---|
| **B1** | as R's B1 (D13) |
| **B2** (95(a), 95(c)) | (a) carried out by the member reader (bool refused everywhere); (b) the reference refuses a stacked frame (D17) |
| **B3** (lists of tracers under `jit`) | **Accepted**, your fix: the engine converts each member with `xnp.asarray` (the module read off the members' leaves) before any shape read; `_index_member` reads a non-array member with `jnp` when its leaves are traced, so `check_index` and the batch's `_W` (now through the member reader) read a list of traced scalars correctly. A list member becomes an array once, at the engine's entry (D14). Checked on the revised prototype: `jax.jit(lambda a, i: a.entries(i))(xj, [[0, 1], [1, 2], [2, 3]])` equals the dense value. Rows in §5.1 (the batch under `newton_cg(use_jit=True)` included) |
| **B4** (the measurement incomplete) | **Accepted**: D7, D8, the member check, S1, S4, M3, M4 added (`k3/proto_edit_r1.py`) and the suite run again (§2.4) |
| B5 | as R's S1 (the fix in `check_vectors`, not in `_sample_shape`: one place for every caller) |
| B6 | as R's M1 |
| B7 | Accepted: the texts listed in prose §5 and its status line (the missing §7 removed: the 21 `Raises` are in §5's list); you write them in full at the start of the build, reviewed before any library line changes (ruled) |
| the four idioms; the order T then A | Accepted (ruled): note §7.1 rewritten (part T on the unchanged library with its red-on-old list moved to part A; part A green at its end); the idioms done by hand and tagged |

## What the new measurement showed (note §2.4)

220 red nodes on the revised prototype: the first run's 215 and 5 more, each read: two tests of the old `check_data`
(deleted with it), one EXPECT row of S4, one placeholder message of the prototype (not a change of K2's rows), and one
finding: **the dense reference may not import `packing`** (pinned), so it states the member rule in its own code. The
same 11 module doctests.
