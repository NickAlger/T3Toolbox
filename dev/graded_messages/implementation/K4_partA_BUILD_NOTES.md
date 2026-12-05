# K4 part A: build notes

The K4 part A implementer, 2026-12-02/03, on the working tree at `35460794` (library = K3's `13439805`). Builds
part A of `K4_DESIGN_NOTE.md` revision 4 (§7.1; revision 3 when this note was begun, §5 takes in revision 4) from the note and `k4/prose_edits.md`, as step scripts in `k4/steps/`.

## 1. Can part A be built as written? Yes, with these readings (none changes a design row)

1. **Which texts are part A's.** Prose §4's intro names sections by numbers one off from its headings ("the
   pages (§4.9)" are §4.8; "the backend batch's sentence and `__repr__` (§4.8)" are §4.5). Read by content: part A
   applies §2 and §3 whole, §4.5 (the backend batch's PAIR and `__repr__`), §4.6 (`__init__`'s PAIR: true of part
   A's tree), §4.7 (`allclose` / `corewise_equal`), and §4.3's import-line PAIR (`fitting.py:78`; needed, since the
   module now defines its own `LeastSquaresBatch`). Part R applies §4.1 to §4.4 (but that PAIR), §4.8 and §5.
2. **The uniform module docstring.** §2 gives part A one sentence; §4.1's PAIR (part R) adds it and a sentence on
   the index ("one integer array"), false in part A's tree. Part A inserts §2's sentence alone; part R's script
   then needs a PAIR from part A's text, not from `2b4965ae`'s (noted for part R).
3. **The interim method sentence** (§4 intro) is written for `ww`. Variants, my choice: the apply family drops
   "; a probe-type result is then a `PackedVectors`" (it has none); the probe transposes and Hessian say "``ww``
   and ``c``"; `unscale_coordinates` says "``scales`` may also be a PackedVectors (...)". The entries methods get
   no sentence (part A does not touch them). Signatures and their shape comments stay as today until part R.
4. **What "accepting beside" means in code:** each per-mode parameter goes through one interim private helper,
   `ut3._accept_packed(value, name, who, noun, shape, N, order)`: a `PackedVectors` is checked by the final
   `_require_packed` (U4, U5) and unwrapped; anything else is returned as it is and goes through today's
   `_check_sample` unchanged. A probe-type result is wrapped `PackedVectors(z, self.shape)` exactly when `ww` was a
   `PackedVectors`. Part R replaces `_accept_packed` by `_require_packed` at each call and deletes `_check_sample`.
   U1 to U3, U7, I1 to I3 are refusals: part R's.
5. **`prepare_batch` in part A** takes `who` and `what` (final signature) and keeps every path that runs today:
   a backend batch, and a ragged frontend batch on a uniform point, are checked and packed with `pack_batch` at
   `x.N` as today (on the frontend batch's `.data`); a packed frontend batch on a uniform point gets E3, E4 and the
   whole check (D5), then `.data`; a packed frontend batch on a ragged point gets E5 (a new form refused); a ragged
   frontend batch on a ragged point is checked and handed over as `.data`. E1 and E2 are part R's. `_frontend_draw`
   calls `prepare_batch` on both layers (today only on the uniform one), so a frontend batch a draw returns reaches
   the backend as `.data`; a backend batch on a ragged `x0` passes as today. `_setup` and `_frontend_draw` gain
   `who`. Interim docstring for `prepare_batch` (§3's says the backend batch is refused).
6. **`LocalModel`, the translation, `_is_packed`, `_check_sample`, `_as_index`:** untouched in part A (part R).
   The translation keeps building the backend batch (`optimizers.py:58` imports it directly).
7. **`LeastSquaresBatch.pack(N=None)`** computes `N` as the largest width of its ragged per-mode members before
   calling `pack_batch` (equal to `pack_batch`'s own default when there is a sample; it also covers a probe batch
   with `y` and no sample, where `pack_batch(N=None)` reads `np.shape(None)[-1]`). The entries kind passes `N`
   through (no edge).
8. **`PackedVectors.allclose`** works on one array operation (both arrays cut to the smaller width, which holds
   every real slot, the padding selected away by a host mask), not a loop over the modes (plan §1.6). Returns a
   boolean of shape `()` (numpy or jax, `xnp`; traceable under `jit`), as revision 4 rules (decision 124); this item
   said a Python `bool` at revision 3. `corewise_equal` returns a Python `bool`.

## 2. The steps (each leaves the tree importable and the suite green but for the switch's own nodes)

| step | what | files |
|---|---|---|
| A1 | backend batch: `_read_kind_and_order(kind, order, who)` (constructor lines moved, words parametrized), `__repr__`, §4.5's sentence | `backend/fitting.py` |
| A2 | `PackedVectors` (class, `validate`, `d`, `N`, `__repr__`, `pack`, `unpack`, `allclose`, `corewise_equal`), its pytree, `__all__`, `_given_where_packed`, `_real_slots`, `_require_packed`, `_accept_packed`; module sentence; top-level export; the 9 + 4 uniform methods accepting a `PackedVectors` (rev. 4's per-kind sentences). One step: the class doctest calls `ux.probe(pv)` | `uniform_tucker_tensor_train.py`, `uniform_manifold.py`, `__init__.py` |
| A3 | the frontend `LeastSquaresBatch`, `prepare_batch` (who, what), `_setup` / `_frontend_draw` / `newton_cg`'s `val_batch` pass `who`; §4.3's import PAIR, §4.6's PAIR | `fitting.py`, `optimizers.py`, `__init__.py` |
| A3_tests | the 7 nodes A3 turns red (measured), converted | three test files |
| A4 | `tests/test_packed_frontend.py` (note §5.1 items 1, 2, 4, 7; the entries methods are part R's) | tests |

A3 is the only step that turns tests red (the export switch and `who`): 7 nodes in `test_least_squares_oracle`,
`test_optimizers_frontend`, `test_aligned_padded_frame_frontend`, measured, converted by `stepA3_tests.py`. The full
run, at the orchestrator's word, gives the final list.

## 3. Imports

`PackedVectors` lives in `t3toolbox/uniform_tucker_tensor_train.py` (the plan's §4.1); it imports `numbers` and
`backend.contractions` (`_read_order`), both downward. `fitting.py` already imports `ut3`, `fb`, `ufit`; it gains no
edge. No ragged module imports a uniform one; the backend imports no frontend module (`backend/fitting.py` gains no
import). `tests/test_import_graph.py` pins none of these edges.

## 4. How the texts are applied

As K3: `k4/steps/_edit.py` (K3's helpers, `PROSE` pointed at `k4/prose_edits.md`, plus `doc_block(target)` reading
§4's `DOC`/`PAIR` blocks as `prose4_apply.py` does). Class texts are pasted from the prose's fenced blocks; every
replacement asserted exactly once; unchanged lines byte for byte; no re-flow of old text; every new line within 120
columns (`Files.write` asserts it). `remake.sh` copies `git archive HEAD` to
`scratchpad/k4_partA_build/tree` and applies the steps named.

## 5. Revision 4 taken in (the orchestrator's message of 23:0x)

`pack(N=None)` passes the largest ragged width to `pack_batch` (a probe batch of `y` or a full weight only packs and
round-trips: tested); `allclose` a 0-d boolean, `xnp`, traceable (tested under `jit`); the per-kind interim sentences
pasted (`UT3Tangent.apply` says "this tangent's", by analogy with `UT3Tangent.probe`: the preamble lists it under the
"this tensor's" item; my choice); B7n in `pack`'s and `unpack`'s docstrings (prose §3, pasted). T2 is the
translation's: part R. No part A test touches the old call form.
