# K6 design, response to review round 1

The K6 implementer, 2026-12-04, answering `K6_DESIGN_REVIEW_r1.md` with the orchestrator's rulings (`K_ARC_DECISIONS.md`
161). `K6_DESIGN_NOTE.md` is now at revision 1 (its header lists the changes), and `k6/prose_edits.md` changes with it
(§0 rows, §1, §2 and §3 regenerated from the revised prototype, §5 recounted). The prototype was remade from
`git archive 533168b7`, in this order: `proto_edit.py ROOT A`, `proto_edit_R.py`, `partT_pages_examples.py`.
- **The refusal table** (`k6/refusals.py`, record `refusals_protoR.txt`): **149 of 149 rows pass**, every named fix run
  to its end.
- **The battery** (`k6/battery.py`): 5,620 cases, 0 differ, both in process on A and saved on `533168b7` then compared
  on R.
- **Doctests:** the seven changed modules' doctests and four pages pass.
- **No new long lines:** no line longer than 120 columns that the tree before did not have.

Every finding is accepted.

**S1 (the member's return): accepted, as ruled.**
- `backend/optimizers._aligned_padded_frame` is kept, not deleted. It is the one call of the member, from
  `_padded_start` (so the public `padded_start` and `newton_cg(padded_from=)`) and from `_cone_reference`. It passes
  `timing=timing` always and checks the result:
  - a `ValueError` for a tuple of another length than four;
  - a `TypeError` for anything else, a list of four included. That is the arc's exception rule; the ruling named a
    `ValueError` for the length, and a non-tuple is a container.
- Both name the geometry's class, what came back, the four elements and `t3toolbox.backend.optimizers.Geometry`. The
  `geom` argument is added for the class's name.
- A member without `timing` keeps Python's `TypeError`.
- The protocol's docstring states the keyword and the four elements, and what each mistake meets.
- **Where:**
  - prose §0 (two S1 rows, and Python's row);
  - note §3.4, D9, §5.1 item 7, mutant M17, §7.3's P19 line;
  - the table: five rows (four through `padded_start`: two, three and five elements, a list; one through
    `newton_cg(padded_from=)`).

**S2 (counts): accepted, widened as ruled.**
- `jets._require_same_count` (new, private) is called by the three functions that pair per-mode sequences by index:
  - `probe_rescale_coordinates` (`sample`, `y`, `scales`);
  - `apply_rescale_coordinates` (`sample`, `scales`);
  - `t3_unscale_coordinates` (its Tucker cores, `scales`).
- Its sequences are annotated `typ.Sized`, since only their `len` is read.
- The scan for pairings (`zip(` and `[i]` over per-mode sequences, its command in note §3.2) lists every pairing, with
  where each is closed.
- The frontend probe face also checks `y`'s container and count, then its widths against the sample's (row F2).
- The "each is scaled on its own" sentence is corrected; it stays true only of the direction rescalings.
- The pinned test this changes is `TestRescaleCoordinates::test_the_backend_functions_do_not_check_scales`: its
  short-list lines become refusals and its length-1 lines stay. It is in the note's part R table. The run through the
  wrappers on the revised R found exactly it as the one new red node (21 now, `k6/red_protoR_compat_nodes.txt`).
- `check_coordinate_scales`' and `t3_unscale_coordinates`' docstrings now say that the count is checked and the widths
  are not.
- **Where:** prose §0 (S2, F1, F2, D2); note §3.2, §3.3, D2, D12, §5.1 item 10, mutants M18 and M19.

**S3 (the page): accepted.**
- `docs/aligned_padded_frame.md`'s "Timing the passes" now says four elements, the fourth `None` unless timed, and
  `None` then too under the uniform whole-loop jit. The edit is in `proto_edit_R.pages`, rendered in prose §3, and the
  page's doctests pass.
- The scan of every sentence on the member's return or its `timing` (the command is in note §6, 69 lines read one by
  one) lists every sentence K6 makes false, each changed in part R. Every other line is true after K6 and says why: the
  phase timing, or the loops, which are not the member.

**m1:** `X` is defined in every docstring that writes `F+X`, as the sample stack `W` and any stack after it (`W + C`
for the data of a fit).

**m2:**
- An apply face given a `PackedVectors` now says `... call <probe twin> on its .unpack())`. This is one helper,
  `_require_one_array`, so the C5 rows get the same words.
- `refusals.py` now runs every named fix to its end: for the `PackedVectors` rows, the probe twin on the `.unpack()`.
  Revision 0 ran it on the ragged data, which hid the two-step fix.
- No row's fix leads into a second refusal (149 of 149).

**m3:** both `*_rescale_coordinates` docstrings say that `order` is read only to check `y`, since the change of
coordinates acts on the mode axis. D3 records why `order` stays.

**m4: taken (D13).**
- `t3_unscale_coordinates` given a uniform `x` raises a `TypeError` in the words that mirror `ut3_unscale_coordinates`'
  K5 refusal and K3's `_require_layout`, naming `ut3_unscale_coordinates`.
- It reads `packing._form(x[0])`, as its twin does. `_require_layout` itself lives in the engine's module and reads a
  frame through `frame_form`, so `data_preparation` does not use it.
- The row's fix runs: the uniform function's dense tensor equals the ragged call's.

**m5:** recorded in note §9 as not closable, with the reviewer's reason.

**O1, O2, O3:** recorded as ruled in note §9; the design follows them.

**`typ.Any`** (prose §5): 25 removed and 5 added, where revision 0 had 31 and 4. `_aligned_padded_frame` is kept, so
its 6 are no longer removed, and its new `geom` (a duck-typed protocol object read for its class's name) is added.

Nothing is running, and the scratch trees are deleted.
