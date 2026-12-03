SIGN OFF

# K5 design review, round 2

Reviewer (Claude), 2026-12-03, evening. What I read: `K5_DESIGN_RESPONSE_r1.md`; the revised texts of
`k5/prose_edits.md` (the helper `_packed_refusal_end` and the endings of the refusal table; F4's sentence in
`ut3_sampling`'s and `utv_sampling`'s module docstrings and in the engine's "The uniform layout" paragraph); and
`k5/proto_edit_r2.py`, whose 97 lines touch only `packing`, the engine's entry reader and `ut3_unscale_coordinates`.
What I ran: the prototype rebuilt with `remake_proto.sh DIR r2`, and my own tools on it. Records:
`scratchpad/k5_reviewer/out/*proto2*`.

| finding | how I checked it on r2 | result |
|---|---|---|
| F1: a `PackedVectors` told to pack | my refusal row E16; the prose's helper and its endings | **resolved.** The message now ends "got a PackedVectors (its .array is the packed array)". The rows E1 to E5, E8 to E10, S2 and O1 all take this ending through the one helper. |
| F2: the rounding class too wide | the note's §2.5 as revised; my values record, r2 against today | **resolved.** Of 550 arrays, 530 are bitwise, 12 differ only by signed zeros and 8 by rounding: exactly `f` (engine probe, both call types), and `query`'s `f` and `f_resolution`, worst 2.2e-16. These are within the listed class; `w_tilde` and everything it seeds stay equal. |
| F3: the TT supercore's junk | my junk matrix, the unscale rows | **resolved.** 27 of 27 rows are clean (r1: 15). |
| F4: the gap open by design not stated | the three texts | **resolved.** The sentence is in all three places, worded as a precondition the caller keeps, and it names the frontend's `PackedVectors` as the way out. |
| F5: the directions refused only after `K` is read | my rows E12 and E13 (cores at their ragged sizes) | **resolved.** Both raise E8 / E9's `TypeError`, naming the converters. |
| F6 to F9 | the note, §5.1 (items 2, 13 and the controls' text), §2.4, §9 O3 | as ruled. Not run beyond the note's own records: they are test plans, and the build checks them. |
| **"r2 changes no engine value"** (the orchestrator asked me to check) | my values record, r1 against r2; my junk matrix, all blocks | **true.** All 550 arrays are bitwise r1's. Engine 444 / 444 clean, held 444 / 444, twins 822 / 822, oracle 84 / 84, unscale 27 / 27. The cast block's four `'w'` rows are D2's choice (the echo keeps its own dtype). |

My refusal table on r2: **64 of 65 rows pass.** The one failure is U10 (`ut3_unscale_coordinates` given a ragged
point): it is the designed S1, but S1 is not in the prototype, which still lets the tuple-unpacking `ValueError`
through. This is not a finding against the design: S1 is in the prose's table and in test items 8 and 10. The build
review checks it first in part R.

Nothing new that I could find. The revision touched only what the findings asked for.

## What each part's build review should check first

Whoever reviews the build: **start your first long run before you read anything** (the lesson of K4's last review).
In every part, compare each value check by key, not by tolerance.

- **Part T** (the tests converted, on the unchanged library):
  1. A `-v` suite run with my witness, `k5/reviewer_tools/k5_ragged_witness.py` (`K5W=<prefix> -p
     k5_ragged_witness`), together with K4's value witness (`k4/reviewer_tools/r5_witness.py`).
  2. Tally by node and subtest label, and the values on the real modes, node by node, against a reviewed run of the
     tree before K5.
  3. Every node my witness saw handing the uniform backend a ragged object, or calling a deleted name, must be converted
     in T or listed for R. On 7 files there were 47 such nodes; the note's red list has 33.
  4. The new apply and entries cases of `TestKpAtTTSlack`: entries has only the first control.
  5. Mutants: the same kills before and after the conversion, on the identical library.
- **Part S** (the selection, the single operations, the shape reads):
  1. `k5_junk_matrix.py` on the built tree: every block 100% clean (cast: only D2's `'w'` rows).
  2. `k5_values.py record`, compared with `records_b7f54141/values_b7f54141.npz`: rounding only in the listed keys.
  3. The library's covering design with junk `inf` and `nan` (the hostile run of item 1, always on; the full matrix in
     the slow tier).
  4. The gate, both counts, at `d = 3, 5, 8`, on both environments.
  5. Mutants M1 to M9.
  6. `TestKpAtTTSlack`'s controls still bite with finite junk.
- **Part R** (the refusals, the deletions, the texts):
  1. `k5_refusals.py`: 65 of 65 rows pass (U10, that is S1, included). Then the prose's §0 table row by row, each with
     its named fix run.
  2. `k5_released.py`, diffed against `records_b7f54141/rel_v265.json` and `rel_head.json`: only the expected changes.
  3. `k5_scan.py`, section A: no reference left in the library, the tests, the doctests or the pages, the frontend's
     three `ut3_operations.unpack_vectors` included.
  4. The texts against the prose (F1's ending, F4's sentence, the deleted names' `:py:` roles).
  5. The import graph.
  6. Mutants M10 to M15.
