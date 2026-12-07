# Uniform polymorphism: when an op shares the ragged code, and when it gets a `ut3_` twin

How the code places a uniform operation: either one function serves ragged and uniform operands
(**polymorphic**; the ragged name is the polymorphic name, per
[`../naming_conventions.md`](../naming_conventions.md)), or it gets a typed `ut3_`/`utv_` **twin**. The
code does both, and the lenses below describe where each appears. They are **lenses, not hard rules**:
apply them with judgment, and flag edge cases rather than forcing them.

## Lens 1 — what does it take and RETURN?

- **Older chain functions accept either layout under the ragged name.** The `tt_*` chain ops (the
  zippers, `tt_squash_tails`, the TT orthogonalization sweeps), `t3_absorb_tucker_into_tt` and
  `fv_conversions.t3_orthogonal_representations` read the layout off the operand and serve both.
- **The sampling functions are typed twins over one engine.** `t3_probe` / `ut3_probe` and the rest
  each serve one layout and refuse the other with a `TypeError` that names the twin
  (`sampling_variables._require_layout`); the engine underneath serves both. The read-outs
  `ut3_norm` / `ut3_inner` are twins of the ragged `t3_norm` / `t3_inner_product` too.

## Lens 2 — if polymorphic, HOW: scan vs map

- **Scans over cores** (carry state along the TT — sweeps) → one polymorphic scan via `xscan`;
  `supercore` and `cores` both index as "core `i`", so the per-core body is shared.
- **Maps over cores** (independent per-core work) → **not** a polymorphic `xmap`: the uniform path
  is a single **einsum over the leading `d` axis** (vectorized — the perf win the uniform layer
  exists for). The two paths share the per-core math but not the loop.

## The mask-once mechanism, and why it works

Mask the inputs once, then run the core algorithm mask-free. The sampling engine masks every input on
entry and every output on exit; its step functions see no mask, so one set of steps serves both layouts.

Why it works: the supercore's leading axis is the core index
([`../uniform_supercore_layout.md`](../uniform_supercore_layout.md)), so `supercore[i]` ≈ ragged
`cores[i]` and per-core code "just works"; and zeroed padding is inert in contractions
(`0 × garbage = 0`, for finite junk), so the read-out's real part matches the ragged result — the
equivalence contract ([`../uniform_equivalence_contract.md`](../uniform_equivalence_contract.md)).
How each op is tested is [`testing_strategy.md`](testing_strategy.md).

The same boundary principle governs the sampling **vectors**: pack once at the boundary
(`backend.sampling.packing`: `pack_vectors`/`unpack_vectors`), never inside the op, and a sampling op is
**strict** about matching operand types — uniform cores with packed vectors, ragged cores with ragged
vectors; a mismatch is a structural error, never a silent auto-pack.

## Orthogonalization inside a read-out

`ut3_norm` and `ut3_inner` orthogonalize with the ordinary uniform sweeps, then read the norm off the
last core. Their jax derivative is a custom rule (the comment block in `ut3_linalg.py`), because the
SVD's derivative is nan at the padded zero singular values.

## Dispatch

Where a function is polymorphic, ragged-vs-uniform is **inferred at the lowest level** (`is_ndarray(...)`
on the operand: one stacked supercore is uniform, a tuple of cores is ragged), exactly like the
numpy/jax dispatch — no flag (`utt_` stays empty by design; [`naming_rules.md`](naming_rules.md)).
