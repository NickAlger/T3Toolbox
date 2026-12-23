# U18. Gaps between the layers, and conveniences

**Purpose.** Missing features and asymmetries between the ragged and the uniform layer, each small. None is cut for
lack of a local consumer: the library is general-purpose, and most of these were found by writing the how-do-I pages
as a user would.

**Kind of session.** A short triage with the maintainer (mostly "add it"), then independent work through the list.
**Size:** large, as a list. **Depends on:** nothing.

## Decided and built, 2026-12-22

The triage: `triage_2026-12-22.html`. The maintainer: "Uniform does not need to have everything that ragged has. If we don't see a clear need or way that uniform
can make things faster, then it is perfectly fine to have the user convert to ragged"; "If the implementation would be a simple roundtrip to ragged, then don't
add it." (now in `docs/contributor/uniform_polymorphism.md`).

| Items | Outcome |
|---|---|
| 1, 17 | Built: a number or a dense tensor on the left. `sum(xx)` starts from 0 and adds a rank; no special case ("I don't want to start twisting our library in knots"): `sum(xx[1:], xx[0])` |
| 2, 4, 9, 12 | Built: `t3_ranks`, `t3tangent_to_ut3tangent` and back, `UT3Masks` exported, `tree_to_numpy` |
| 3 | `sum_stack(axis=)` built. `x[0]` rejected: "Slice of the tensor is what most mathematicians would expect" |
| 6 | `size`, `data_size` built. `to_vector`, `from_vector` left out (lean). `core_shapes` left out: the ranks differ over a stack, so there is no one shape |
| 8 | `resize` left out: augmenting inside the uniform layer does not use it. `share`, `continuation_ranks`: with U8, if uniform does them better |
| 20 | Other widths `N` built. Joining at different masks: rejected, firm |
| U16 item 2 | Built: `stack`, `unstack`, `reverse` of uniform weights |
| 10, 14 | Left in the backend |
| 5, 13 | Moot, done |

**Open, and where:** 7 (sums over modes; not taken up in U8, still here); 11 (seeds) a design of its own; 15, 16 with U12; 18 with U13; 19, 21 (stacks of corewise vectors, stacking stacked frames) later.

## Items

Sources: `LF` = `dev/archive/howdoi_pages_2026-12-05/LIBRARY_FINDINGS.md`; `08` =
`dev/archive/refactor_notes_2026-12-20/08_ROADMAP.md`.

| # | What | Came from | Checked | Kind |
|---|---|---|---|---|
| 1 | No `__radd__`: `1.5 + x` and `sum([x, y])` raise (LF #1) | LF | ran | F |
| 2 | No backend helper to read ranks off raw cores (LF #13) | LF | grep | F |
| 3 | No indexing or slicing of stacks; the uniform `sum_stack` has no `axis`; `to_t3()` of a stacked uniform T3 returns a tuple (LF #15, #16, #20) | LF | ran | F |
| 4 | No backend whole-tangent ragged-uniform conversion; no uniform flat-vector helper (`UT3Tangent` has `save`, no `to_vector`) (LF #21, #45, #36) | LF | grep/ran | F |
| 5 | No uniform backend sum, scale or norm of coordinates (maybe moot: coordinates are bare pairs now) (LF #23) | LF | read | F? |
| 6 | `UniformTuckerTensorTrain` lacks `size`, `data_size`, `core_shapes`, `to_vector`, `from_vector`, `has_numerically_minimal_ranks` (LF #40) | LF | ran | F |
| 7 | No uniform partial `sum(axis=)`; tangents have no `sum`; no helper to weight one mode's index (LF #69, #71) | LF | ran/grep | F |
| 8 | No uniform `share`, `resize`, `continuation_ranks` (LF #104) | LF | ran | F |
| 9 | `UT3Masks` not exported at the top level (LF #110; confirmed 2026-12-21: not exported) | LF | ran | F |
| 10 | No frontend dense TT-SVD or Tucker SVD; no warning when a tolerance yields a T3 bigger than the array (LF #114) | LF | ran | F |
| 11 | No random constructor takes a `seed` or `rng`; jax draws come from numpy; the legacy global random stream caused two test flakes. A small design of its own (LF #115) | LF; 08 §5d | ran (signatures) | D then B |
| 12 | Pytree and jax utilities: over raw uniform data, frames as leaves, `ravel_pytree`, no `tree_to_numpy` (LF #46, #47, #48, #52) | LF | no | Doc/F |
| 13 | `UT3Tangent.__truediv__` absent | 08 §5d | no | F |
| 14 | From the 2026.2 recon backlog (re-verify): frontend access to `edge_condition_numbers` and `t3_tie_tucker_factors` (renamed `tucker_tie_factors` in the matcher arc); `core_shapes` against `get_core_shapes` | 08 §5g item 51 | no | I |
| 15 | Scoring a fit in derivative form takes three calls (`affine_jet`, `probe(order=)`, `probe_taylor_to_derivatives`), where 2026.5.0 had one method; every consumer with derivative data writes the line | U1, the dry port | ran | D |
| 16 | The validation batch of a derivative fit is built by hand beside the training one, with the block weight repeated and a second `.pack(N=)` | U1, the dry port | ran | D |
| 17 | `X + x`, a dense array on the left, raises numpy's message, which does not say to write `x + X` (`X * x` is fine as it is: the maintainer, 2026-12-21) | U4 | ran | message |
| 18 | `(x - y).norm()` loses accuracy when `x` and `y` are in different gauges (error about `eps ‖T‖²`). The better route exists privately, `_tt_difference_norm` (`fv_operations.py`). A public function, or `-` then `norm` using it? The maintainer, 2026-11-17: for later, after the refactor | 08 §1b | read | D |
| 19 | The stacks of a corewise vector: one stack today, where the maintainer's model is that the point carries `C` and the perturbation `K+C`; the masks of a stacked uniform corewise vector; `UT3CorewiseTangent.data` still a plain UT3 tuple with shape and masks. "Note it for later. This requires more thinking about the meaning of corewise tangents" (2026-12-18). The full note: `carried_over.md` of U2, "The stacks of a corewise vector" | U2 | read | D then B |
| 20 | `+`, `-`, `inner`, `allclose` and `ut3_weighted_inner` refuse two uniform T3s padded to different mode widths `N`, which nothing needs; `UT3.concatenate` refuses a seam whose masks have as many real slots in other places (`ut3_masking._real_slots_first` would settle it) | U2, the audit | ran | F |
| 21 | `stack_frame` fails on leaves whose frames are already stacked: a limitation to state, or support; what `size` per element and `data_size` per stack mean | U2 | ran | D |

## Read first

`docs/ragged_uniform.md`; `docs/contributor/uniform_polymorphism.md`; the "Stacking" and "Ragged and uniform" sections
of `LIBRARY_FINDINGS.md`.

## Questions for the maintainer

1. The triage: which to add (most are "add it"); item 11's design.
