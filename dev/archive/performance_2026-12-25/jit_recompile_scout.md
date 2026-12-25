# Scout: when jax recompiles on the uniform layer (2026-12-04)

Question: do the "How do I ...?" pages agree on when a jitted function recompiles, and are they
right? Short answer: the rule is **a jitted function of a uniform object recompiles whenever its
masks change, which means whenever the ranks change, even at fixed padded sizes `N`, `n`, `r`**.
The maintainer's understanding is correct. Nothing in the library, its docs or `dev/` implements or
plans avoiding recompiles under rank changes. One page said the opposite (`ragged_uniform.md`), and
two were misleading (`ranks.md`, `rounding.md`). All three are now fixed, and `numpy_jax.md` gained
a tested trace count for stacks.

## 1. The mechanism (read from source; the released export and the refactor head agree)

- `UniformTuckerTensorTrain` is registered with children `(tucker_supercore, tt_supercore)` and
  aux `(shape, UT3Masks)` (`t3toolbox/uniform_tucker_tensor_train.py`, the `register_pytree_node`
  block near line 1439 in 2026.5.0). `UT3Frame` and `UT3Variations` follow the same pattern, with aux
  `(shape, UT3FrameMasks / UT3VariationsMasks)` (`uniform_frame_variations_format.py`, near line 1523).
  `UT3Tangent` has children `(frame, variations)` and no aux of its own (`uniform_manifold.py`), so its
  key is the two holders' masks.
- The mask holders use `common.ValueHashedMasks` (`backend/common.py`, around line 573): hash and eq over
  `(shape, dtype, bytes)` of each mask. So jit's cache key is the mask **content**. Equal masks reuse
  the program, and any change of content recompiles. The masks are always host numpy. A traced mask
  is refused (`require_concrete_masks`).
- The design docs say the same: `docs/uniform_masks_vs_ranks.md` l.31-34 ("a recompile happens exactly
  when the ranks genuinely change"), `docs/contributor/uniform_rank_masks_rationale.md` l.68,
  `docs/contributor/uniform_pytree_composition.md` l.54-60, and `docs/uniform_backend_jit_recipe.md`
  (masks closed over, so they compile once per mask set).

## 2. Experiment: trace counts

A Python side effect in the jitted body counted the traces. The script ran under jax 0.10 (py3.11) and
jax 0.4.30 (py3.9), each against the released library and the refactor head. All four outputs were
byte-identical.

| Case | Uniform T3 | Uniform tangent | Backend (supercores traced, masks closed over) | Ragged |
|---|---|---|---|---|
| same object twice | reuses | reuses | reuses (same jitted function) | reuses |
| new values, same masks (incl. a rebuilt object with equal masks; numpy vs jax supercores) | reuses | reuses (new frame each step) | **recompiles** if the closure is rebuilt (a new jitted function); reuses if the same closure gets new supercores | reuses |
| same `N, n, r`, different ranks (different masks) | **recompiles** | **recompiles** | **recompiles** | n/a (ranks are shapes): **recompiles** |
| different padded sizes | **recompiles** | **recompiles** | **recompiles** | n/a |
| stack of mixed ranks: new values, same per-element ranks | reuses | (not run) | n/a | n/a |
| stack of mixed ranks: the same ranks assigned to elements the other way | **recompiles** | (not run) | n/a | n/a |
| masks passed as traced arguments (`jax.jit(ut3_norm)(data)`) | n/a | n/a | `ValueError` (refused) | n/a |
| masks passed as a static arg via a `UT3Masks` holder | n/a | n/a | equal masks reuse; different masks recompile | n/a |

Rule: on the uniform layer, the compile key is the shape, the stack shape, the dtype, the padded sizes
**and the mask content** (every element's ranks, in stack order). New values never recompile. New
ranks always do, whatever the padded sizes. A ragged object behaves the same, since its ranks are its
array shapes.

## 3. What exists toward avoiding recompiles under rank changes

Nothing for objects or optimizers. Specifically:

- **No implementation, test, plan or design note** proposes traced masks, rank bucketing, or growing
  `r` rarely while the ranks grow often. A grep of `t3toolbox/`, `tests/`, `docs/`, `docs/contributor/`
  and `dev/` (including `dev/HANDOFF.md`, `dev/sharded_fitting_plan.md`, `dev/archive/graded_messages_2026-12-05/` and
  `dev/archive/`) for recompil, retrace, traced mask, device_put, bucket and dynamic rank finds only
  the opposite stance. The graded-messages refactor keeps it explicitly:
  `dev/archive/graded_messages_2026-12-05/PART1_PLAN.md` l.2451 ("a rank change does [recompile], as today") and
  `dev/archive/graded_messages_2026-12-05/TARGET_DECISIONS.md` l.2826 ("A rank change recompiles, as today").
  `dev/archive/uniform_fix_plan.md` l.110-112 and `docs/contributor/uniform_internals.md` l.83 call a
  recompile at a rank-continuation stage boundary "correct and rare".
- **The one kernel that takes masks as data:** `backend/linalg.py::pad_safe_svd` (docstring around
  l.596-597: "Masks are runtime data of static length: under jax they may be traced ..., and one jit
  compile covers every mask pattern"). It is tested with traced masks in
  `tests/test_dispatch.py::test_jit_pad_safe_svd` (asserts `_cache_size() == 1` over 4 patterns). It is
  an internal SVD primitive: every library caller passes host-numpy masks, and no T3-level
  operation accepts traced masks.
- **Passing remarks:** `dev/archive/graded_messages_2026-12-05/PACKING_PLAN.md` l.403 and `PACKING_PLAN_NOTES.md` l.296
  note that masking by selection (`where`) "would work with traced masks". That is a property, not a plan.
- **`jax.device_put`** appears only as a deferred option for the *eager* per-call mask transfer
  (`docs/contributor/uniform_pytree_composition.md` l.126; `uniform_rank_masks_rationale.md` l.141). It
  is unrelated to recompiles.
- **Related but different:** `ufv_aligned_augmented_frame` compacts to `level_widths` "so Newton can start
  from it without recompiling" (`uniform_frame_variations_format.py`, around l.1627). That means its
  frame has the same structure as the frame the optimizer computes at the grown point. It does not
  avoid the recompile that the rank change itself causes.

## 4. What the padded sizes buy today

- Objects of **different ranks share one layout**, so they can be stacked into one object, added
  (`+` needs equal `N`), and batched through one program. A stack of mixed ranks compiles once for
  that assignment of ranks to elements.
- **Array shapes stay fixed** across a rank change (resize with the old `n`, `r`; `T3BasePoint.augmented`;
  the compacted aligned frame), so a grown object still stacks with the old layout and pairs with
  frames of that layout.
- The core index leads the supercore, so per-core loops are a `lax.scan`
  (`docs/uniform_supercore_layout.md`).
- Padding does **not** save a compile at a rank change. Within a fixed-rank stage nothing recompiles,
  with or without spare padding.

## 5. Page statements (all thirteen pages)

Statements about recompiling, compile-once, jit and ranks, jit and padding, or what the padded sizes
are for. `marginals.md`, `tensor_trains.md`, `checking.md` and `create.md` have none beyond plain
definitions of `N`, `n`, `r` (`create.md` l.390-397, true).

| Page, line | Old wording | Verdict | New wording |
|---|---|---|---|
| numpy_jax 8-11 | "The structure is compiled in (shape, ranks, stack shape, dtype, and for uniform objects the padded sizes): new values reuse ..., a new structure compiles a new one." | true | unchanged |
| numpy_jax 185-186 | "New ranks are a new structure and compile again" (ragged, trace-counted) | true | unchanged |
| numpy_jax 220-221 | rank cap static; "each new cap compiles once" | true | unchanged |
| numpy_jax 241-243 | a tolerance cannot work under jit | true | unchanged |
| numpy_jax 261-262 | "The ranks of a uniform T3 are also compiled in, so new ranks recompile there too" | true | unchanged |
| numpy_jax 285-287 | shape and rank masks as compile-time structure | true | unchanged |
| numpy_jax 316-318 | "Different ranks do [recompile], even at the same padded sizes" (trace-counted) | true | unchanged; **added** a trace-counted stack example: "A stack's masks hold the ranks of every element, so the same two T3s stacked in the other order compile again, while new values in the same order do not" |
| numpy_jax 342-344 | a `T3Tangent` step "compiles once ... at every new frame of the same ranks" | true | unchanged |
| numpy_jax 371-372 | uniform frame masks compiled in; a frame rebuilt at the same ranks "still compiles once" | true | unchanged |
| numpy_jax 484-487 | masks become constants of the compiled program | true | unchanged |
| numpy_jax 567-568, 603-604 and the table row | trace the supercores, close over the masks; the recipe "compiled once" | true (at fixed ranks) | unchanged |
| ragged_uniform 12 | "That layout suits `jit` and GPUs." | true | unchanged |
| ragged_uniform 128-129 | "Room above the real ranks also lets an algorithm raise the ranks later without changing array shapes, which is what keeps a jitted program from recompiling." | **false** (contradicts numpy_jax 316-318) | "... without changing array shapes, so the grown T3 still stacks with the old layout. A jitted function still recompiles: the ranks are compiled in, not only the padded sizes ([what recompiles](numpy_jax.md#uniform-objects-under-jit))." |
| ranks 237-239 | "Pass the old widths to keep the layout, so that stacks and jitted programs built for it still fit" | **misleading** (the shapes fit, but the program recompiles) | "... so that it still stacks with T3s of that layout (...); a jitted function compiles again all the same, since the ranks are compiled in ([NumPy and JAX](numpy_jax.md#uniform-objects-under-jit))" |
| ranks 404-405 | the compacted aligned frame "can stand in for that frame without new shapes" | true | unchanged |
| ranks 466-467 | the movement record has a fixed length "so that a jitted loop has a fixed shape" | true | unchanged |
| rounding 274-275 | "A tolerance would make the output shape depend on the data, which `jit` cannot compile." | **misleading**: the uniform `t3svd`'s padded output sizes come from the caps, so it is the ranks (masks), not the array shape, that a tolerance would make data-dependent | "A tolerance would make the ranks depend on the data, and the ranks of a uniform T3 are fixed when `jit` compiles ([NumPy and JAX](numpy_jax.md#rank-caps-and-tolerances))." |
| arithmetic 313 | uniform pads the cores "for `jit` and GPUs" | true | unchanged |
| arithmetic 442, tangent_vectors 350 | safe-mode checks are off under `jit` | true | unchanged |
| outside_tools 504-507 | masks are static data, not leaves; "two uniform trees match only if their masks are equal" | true | unchanged |
| stacking 263 | "The padding, not the ranks, must agree. So a uniform stack can batch T3s of different ranks" | true (no jit claim) | unchanged |
| stacking 358 | a stacked uniform T3 cannot be `vmap`ped | true | unchanged |
| orthogonalize 416 | "When a rank drops, the mask shrinks, but the padded sizes `n` and `r` stay" | true (no jit claim) | unchanged |
| index 155 | "know what recompiles" (link) | true | unchanged |

Totals: 24 statements on 10 pages; 3 changed (1 false, 2 misleading), 1 tested example added. Every
changed page passes the drift guard on both exports under both jax versions.
