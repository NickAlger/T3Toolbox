# K4 design, response to round 1

The K4 implementer, 2026-12-02 (09:40 to 09:50 CT), to `K4_DESIGN_REVIEW_r1.md` (NOT YET) with the orchestrator's
rulings and decision 117 (O1, O2 ruled yes). `K4_DESIGN_NOTE.md` and `k4/prose_edits.md` are revised in place to
revision 1 (each has a banner). Runs this round: light only, on the revised prototype (`k4/proto_edit.py` then
`k4/proto_edit_r1.py`): the old form with packed samples on `v2026.5.0`, the base and the prototype
(`k4/released_fits_records_r1.txt`); `jax.eval_shape` through the class and the batch; the uniform entries passage. No
suite run. Nothing left running; the scratch trees deleted.

| finding | answer | where |
|---|---|---|
| **F1** (blocking): the translation drops an old packed sample | **Accepted, done.** `_old_fit` reads the sample first (`_old_sample_ragged`): an array of the point's `N` (input jets; either array of `(ww, pp)`; a packed `val_sample`; an old draw's packed arrays) is unpacked with `x0.shape`; another width is refused, row T1 (D15: as 2026.5.0 and today refuse it through the engine; narrower than a mode size is the same row). Measured on three trees: probe packed sample with ragged and with packed data, apply packed with a packed `val_sample`, `probe_derivatives` packed `(ww, pp)`, `mc_sgd` with an old draw of packed arrays: the same fitted tensor on 2026.5.0, the base and the revised prototype (10 digits); `N + 2`: refused on all three. Pins with the 2026.5.0 numbers in §5.1 item 9. §3.12 has the two new rows | note §0, §3.10, §3.12, §5.1 (9), D15; prose §0 T1; `k4/proto_edit_r1.py`; `k4/released_fits.py` (rows added), records `_r1` |
| **F2**: `tests/_fits.py` by import | **Accepted, done.** Conversion by flow: the batch's class follows the entry it reaches; `_fits.py` keeps the backend class, only `old_model` builds the frontend batch; the backend's own batch tests stay backend tests | note §5.2 CALL-B |
| **F3**: junk-robustness promised beyond K4's tree | **Accepted, done.** The class docstring says "any finite value"; the note's §3.1 says the stronger sentence is K5's, with the reviewer's measurements; the custom-loss walk writes its relative misfit with `where` | prose §2; note §3.1, §3.11 |
| **F4**: `data_metric`'s result not canonical | **Accepted as recommended, done.** The frontend `data_metric` selects the padding with its mode sizes (D17); `take` returns the batch's own padding and says so | note §3.5, D17; prose §3 (`data_metric`, `take`); test §5.1 (4) |
| **F5**: a packed batch's structural error after the setup | **Accepted, done.** `prepare_batch` checks a packed batch whole too (D5's unpacked check), unless `check=False` | note §3.6; prose §3 (`prepare_batch`) |
| **F6**: `ShapeDtypeStruct` refused | **Accepted, done.** The validation reads `array` by its structure (`shape`, `ndim`, `dtype`, not a tuple or a list); the precedent is the uniform T3's (D16), stated with why; `jax.eval_shape` of `ux.probe(pv)` and of a `local_model` objective on a packed batch run on the revised prototype and are §5.1 rows; the `vmap` sentence ("not supported, and not always refused") | note §3.1, D16, §5.1 (1); prose §0 P1, §2 |
| **F7**: part T's witness cannot see through a change of form | **Accepted, done.** Part T compares the real modes; the reviewer's `k4_witness.py` / `k4_values_record.py` named; nodes refused only in part R compare as unchanged | note §7.1 |
| **F8**: a `PackedVectors` where a bare array is due | **Accepted, done**: row U7 (`TypeError` naming `.array`), a test row | prose §0 U7; note §5.1 (3) |
| **F9**: the ragged `c` given a `PackedVectors` | **Accepted, done**: O5 extended to the ragged `c` (and `T3Tangent.probe_transpose`'s) | note §9 O5 |
| **F10**: no way back from a packed batch | **Done as ruled:** E5 names the per-member route; `LeastSquaresBatch.unpack()` is open point **O9 (M)**, both sides, recommendation: not now | prose §0 E5; note §9 O9 |
| **F11**: the uniform entries passage | **Accepted, done**: a list refused, `np.unravel_index`, `np.array((True, 0, 1))` read as `int64` by numpy; 32 examples, run | prose §5; `k4/drafts/doc_uniform_entries.txt` |
| **F12**: annotations | **Accepted, done**: `'t3toolbox.backend.fitting.LeastSquaresBatch'` written out in prose §1; `typ.Union[..., object]` listed as a `typ.Any` in all but name for the audit | prose §1; note §7.3 |
| **F13**: "passes unread" | **Accepted, done**: "its arrays pass unread; its `check`, if it has one, is called where it enters" | prose §3 (class, `prepare_batch`) |
| **F14**: a test green for the wrong reason | **Accepted; the rule and the one node are in §5.2 (MASKED); the scan for others is not yet done**: owed at the start of part T (no suite or witness run this round) | note §5.2 |
| D4 (`from e`) | **Accepted, done** | note D4 |
| O1, O2 | **Ruled yes (decision 117)**; `allclose` raises on other mode sizes; texts in full (doctests with the other listed texts, before the build) | note §3.1, §9; prose §0 P8, P9, §1, §2 |
| O3 | **Open with the maintainer**: the design kept as (a); the three options written as the reviewer states them, recommendation (a) | note §9 O3 |
| O8's caution (part A's texts) | **Accepted** | note §9 O8 |
