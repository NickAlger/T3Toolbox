# K5 design, response to round 1

The K5 implementer, 2026-12-03, to `K5_DESIGN_REVIEW_r1.md` with the orchestrator's rulings. The note is at revision 1
(`K5_DESIGN_NOTE.md`, its banner lists what changed), the texts likewise (`k5/prose_edits.md`). The prototype is now
`proto_edit.py`, `proto_edit_r1.py`, `proto_edit_r2.py` (`k5/remake_proto.sh DIR r2`); light runs only on it, no suite.

| finding | answer | where |
|---|---|---|
| **F1** a `PackedVectors` told to pack | **Accepted.** One ending for every packed-only refusal, `packing._packed_refusal_end(value, fix)`, beside K4's `_ragged_refusal_end`, the one place the backend recognises the class (by its type's name): "got a PackedVectors (its .array is the packed array)", with no fix after it; anything else is named, then the fix. Rows E1 to E5, E8 to E10, S2, O1. Measured on the r2 prototype: E1, E3, E4, E5, S2 given a `PackedVectors` end so. Test item 10 gains a `PackedVectors` row per argument, its fix (`.array`) run | prose §0 (the helper in full); note §3.2, §5.1 item 10 |
| **F2** the rounding class too wide | **Accepted.** The class is exactly the keys measured to move: the probe kind's `f` and `Jp_norm_sq` of the engine (my record), the oracle's `f` and `f_resolution` (yours), and the optimizers' losses downstream of them; every other key held to equal values (bitwise or signed zeros), `w_tilde` and all it seeds, `r_block_sumsq`, `y_block_sumsq` included. One part S stays (your withdrawal noted) | note §2.5, §7.1 |
| **F3** the TT supercore's junk | **Ruled: select; done.** `ut3_unscale_coordinates` selects the TT supercore with its masks (the left bonds and the down mask: `left[:-1] & down & left[1:]`); its real slots are returned as given. Measured on r2: with `inf` and with `nan` in the TT padding, the output finite, its padding zero, its real block bitwise the input's | note §3.6, §5.1 item 8; prose §1 (the return comment), §4 (the docstring's two paragraphs) |
| **F4** the open gap not said | **Accepted.** One sentence, worded as a precondition the backend user keeps, in `ut3_sampling`'s and `utv_sampling`'s module docstrings and in the engine's "The uniform layout" paragraph: a packed array carries no mode sizes; one packed for other mode sizes at the same `N` is accepted with no error and read wrongly; check the ragged data first, or use the frontend's `PackedVectors` | prose §2, §3 |
| **F5** `K` read before the refusal | **Accepted.** The prototype's reader now checks the directions and `Vc` before `_read_setting` (r2); a tuple of cores of their ragged sizes meets E8 or E9 (measured: `variations` from a ragged tangent, `core_directions` from a ragged tensor's `.data`). Item 10's E8 and E9 rows use cores of their ragged sizes and of the padded sizes. E8 and E9 name the direction and its core axes (`the direction V is one supercore, (d,)+K+C+(nU,N)`) | note §3.2, §5.1 item 10; prose §0 |
| **F6** the packed steps against the dense reference | **Accepted.** §5.1 item 13: one uniform engine case against `sampling_definitions` (`f`, `r_block_sumsq`, `g`, `Jp_norm_sq`), both weights, `K` and `C`, sizes that coincide (`d = n + 1`, `W` and `K` of size `d`); and one where the sizes differ by mode and by axis | note §5.1 item 13 |
| **F7** the jaxpr count | **Accepted.** `gate_program_size.py --jaxpr` counts recursively through every sub-jaxpr. Measured: today all 16 grow (`xi` 94, 146; the probe oracle 524, 628); on r2 none, at `d = 3, 5, 8` (`xi` 13; `f` 108; the probe oracle 395). The record gains both. The `W` point taken as you put it (a bar in `d` only) | note §2.4, D11; `k5/gate_program_size_record.txt` |
| **F8** the controls with non-finite junk | **Accepted.** `TestKpAtTTSlack`'s controls keep finite junk, said in their docstrings; named in "what K5 leaves for K7" as an opt-out K7's hostile default must leave them | note §5.1 |
| **F9** a cheaper junk matrix | **Ruled (O3): two always-on runs**, `'finite'` and `'hostile'` (`+inf`, `-inf`, `nan` mixed in one call), and **the full matrix value by value in the slow tier**; item 2's bitwise check on the hostile run (slow tier: each value) | note §5.1 items 1, 2; §9 O3 |

**The orchestrator's other rulings, carried:** O1 (put to the maintainer with `frame_padded_width`; designed with it),
O2, O4, O5 accepted; the note's §9 records each.

**Rerun on the r2 prototype:** the prose's doctests (`k5/doctests_run.txt`: all pass); the refusal rows E1 to E10 and
S2 by hand (`k5/r2check.py`, the words above); F3's TT selection; the gate, both counts (0 of 16 grow).
The battery and the junk matrix are not rerun: r2 changes no engine value, only refusals and the TT padding of
`ut3_unscale_coordinates`, which F3's own check covers.
