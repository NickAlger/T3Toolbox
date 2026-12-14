# K4 design, response to round 2

The K4 implementer, 2026-12-02 night, to `K4_DESIGN_REVIEW_r2.md` (NOT YET on S1, S2) with the orchestrator's rulings
(all accepted; S2 ruled: as the uniform tensor train's `allclose`). The note and the prose are revised to revision 4.
Runs (light only), on the prototype rebuilt with `k4/proto_edit_r4.py` (S1, B7n, S2, M4): the drafted doctests
(`doc_batch`, `doc_batch_unpack`, `doc_uniform_entries`: pass); with §4 pasted (`prose4_apply.py --proto`) the whole
package's module doctests, 338 passed; the released-fits rows identical to revision 1's prototype but for T1's words,
which carry the optimizer's name (P-3); S1's two batches, B7n, `allclose` under `jit` with junk in the padding, and T2,
each measured. Nothing running; scratch deleted.

| finding | answer | where |
|---|---|---|
| **S1** `pack()` at `N=None` reaching `pack_batch`'s `IndexError` | **Done.** The frontend `pack` passes `N = max` of the ragged per-mode members' widths when `N` is `None`; a probe batch of `y` only and of a full weight only pack and round-trip (measured); the note's sentence now true; test rows | note §3.5, §5.1 (4); prose §3 `pack`; `proto_edit_r4.py` |
| **S2** `allclose`'s type, traceability, oracle | **Done as ruled:** a boolean of shape `()` with `xnp`, running under `jit` (measured: `Array(True)`); "one verdict for the whole object, its stacks included" in the docstring; the test's oracle the documented norm test written out with `np.linalg.norm`, junk written into one object's padding. `corewise_equal` checked against the precedent: `UniformTuckerTensorTrain.corewise_equal` returns a Python `bool` and reads values, so ours does the same (stated) | note §3.1, §5.1 (1); prose §0 P9, §1, §4.7; `proto_edit_r4.py` |
| **M1** part A's interim sentence | **Done:** one sentence per kind of method (apply-type, probe-type, `c`-taking, `unscale_coordinates`), the entries methods unchanged in part A | prose §4 preamble |
| **M2** B7n in `pack`/`unpack` | **Done** | prose §3 |
| **M3** `ValueError` masking | **Done:** the rule for part T (match the engine's words or call the twin on `.array`; part T lists every converted `assertRaises(ValueError)` site, the reviewer's `r2_masked_scan.py --all`) | note §5.2 |
| **M4** the old form on a ragged start, packed sample | **Done:** T2, a `TypeError` in the translation's words (measured) | note §3.10; prose §0 T2, §4.4 |
| **M5** adam on a manifold | **Done:** §5.1 item 9 says K4 pins no 2026.5.0 number for it (decision 123) | note §5.1 (9) |
