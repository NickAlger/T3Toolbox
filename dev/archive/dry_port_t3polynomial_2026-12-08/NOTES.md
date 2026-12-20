# Dry port of T3Polynomial (P18)

_**Names:** written before the redesign of frames, tangents and geometries (built 2026-12-12 to 12-14). Where this page says "variations", `frame_variations_format`, `uniform_manifold`, `shared_geometry`, `T3Variations`, "carriers" or `project` on a geometry, read it through `../names_after_the_redesign.md`._

T3Polynomial's main fit runs through this branch's interface, with neither repository changed:
`dry_port.py` replaces two functions in its own process, by assignment, and runs T3Polynomial's two
continuation ladders on its toy problem on `'ragged'`, `'uniform'` and `'uniform_jax'`. All checks pass;
the record is `output.txt` (T3Toolbox `graded-messages` at 6e3f046f, T3Polynomial at dbda0de).

## Run it

From the T3Toolbox root (about 4.5 minutes on the 4-core laptop; it writes nothing into T3Polynomial):

    PYTHONPATH=$PWD <env-python> dev/dry_port_t3polynomial/dry_port.py /path/to/T3Polynomial

It exits 1 if a check fails.

## What it checks

| Check | How | Result |
|---|---|---|
| `fit_rank_continuation`, levels (3, 4), per-slot weight `(J+1,)`, each backend | the criterion of T3Polynomial's `tests/test_fitting_recovery.py`: best validation misfit and fresh-point function error < 0.05, and < 0.2 × the seed's error | val 3.8e-3 to 3.9e-3, function error 3.0e-3 on all three |
| `fit_rank_continuation_adaptive`, 2 levels, per-block weight `(degree+1, J+1)`, each backend | the same test's adaptive tolerance, 0.10 | val 2.0e-2 to 2.1e-2, function error 1.6e-2 on all three |
| stats keys it reads | `newton_steps`, `newton_accepted`, `stop_reason`, `history` (with `g0_reference`, `g0norm`, `hessian` on its rows), `diagnostics`, `losses`; adaptive: `start_frame`, `start_movements`, `cone_movements` | present, sensible values |
| options it passes | `padded_from` (via `padded_start=True`), `g0_reference='cone'`, `hessian='exact'`, `cg_forcing_power=1.0`, `gtol_rel`, `max_newton`, `verbose`, `use_jit`, and `chunk_size` (dropped) | accepted, and the history rows show them in effect |
| display table | `newton_verbose=True` | printed, with the train\|val columns; the record carries `diagnostics` |
| jet order 0 | a direct `_newton_fit` at `J = 0` (batch at jet shape `(0,)`) | runs, loss falls |

Levels (3, 4), not (1, 2), for the uniform ladder: the toy's coefficients decay as 0.4^p over four terms,
so no rank-2 fit can reach the test's 0.05; two levels that can were chosen instead.

## The two replacements

1. `t3polynomial.fitting._newton_fit`, same signature. Its own guards (the `g0norm_newton=None` refusal,
   the warm-start warning, `gtol_rel` default) and its uniform / jax handling of `X0` and `padded_from`
   are kept. New: `chunk_size` is dropped; `prepare_probe_derivative_data((J,), data, block, validation=val_data)`
   converts data, validation data and weight; `LeastSquaresBatch('probe', (J,), affine_jet(ww, pp), y, block_weight=...)`
   and a validation batch with the same block weight, packed at `ux0.N` for a uniform point; then
   `newton_cg(geometry, LeastSquaresOracle(), batch, X0, val_batch=..., **kwargs)`.
2. `TuckerTensorTrain.probe_derivatives(ww, pp, J)` =
   `probe_taylor_to_derivatives((J,), X.probe(affine_jet(ww, pp), order=(J,)))`. T3Polynomial calls it on
   the ragged class only (its iterates are always ragged after `_newton_fit`).

**The weight.** 2026.5.0's weight multiplied the residual (`½‖ω ⊙ r‖²`), a bare `(J+1,)` vector being
one number per slot, the same in every mode (`_canonical_weight` at v2026.5.0). So:

| T3Polynomial's weight | Becomes |
|---|---|
| `(J+1,)` (`per_order_weights`) | `block_weight = tile(w, (d, 1))`, then times `k!` at slot `k` |
| `(degree+1, J+1)` (`per_block_weights`) | `block_weight = w`, then times `k!` |
| `None` | `block_weight=None`: `prepare_probe_derivative_data` returns the `k!` table (ones on derivatives) |

All three are block weights; no full weight is needed. The `k!` is applied by `prepare_probe_derivative_data`.

## Library calls in `t3polynomial/` that this branch breaks

Only `t3polynomial/fitting.py` imports the library. Everything else it uses still works unchanged:
`from_t3(X, N=)`, the `UniformTuckerTensorTrain` constructor and `.tucker_supercore` / `.tt_supercore` /
`.masks` / `.N`, `to_t3`, `resize`, `continuation_ranks`, `has_shared_tucker_factors`, `manifold_dim`,
`MANIFOLD`, `UNIFORM_MANIFOLD`, `shared_geometry.shared`, and `T.probe(ww)` in `polynomial_predict`.

| Where (at dbda0de) | 2026.5.0 call | Becomes |
|---|---|---|
| `fitting.py:225`, `:236` | `topt.newton_cg(geom, 'probe_derivatives', (ww, pp), data, X0, order=J, weight=w, val_sample=, val_data=, ...)` | `prepare_probe_derivative_data` + `LeastSquaresBatch('probe', (J,), affine_jet(ww, pp), y, block_weight=)` (`.pack(N=ux0.N)` on a uniform point) + `newton_cg(geom, LeastSquaresOracle(), batch, X0, val_batch=, ...)` |
| `fitting.py:384-385`, `:597-598` | `X.probe_derivatives(ww, pp, J)` | `probe_taylor_to_derivatives((J,), X.probe(affine_jet(ww, pp), order=(J,)))` |
| `newton_kwargs={'chunk_size': None}` (its docstrings, lines 74-78, 459, 529-530; its scripts) | `chunk_size=` | removed; `newton_cg` raises `TypeError` on it |
| module and function docstrings | the `'probe_derivatives'` kind, `weight=`, the bare-vector rule | prose |

## Files in T3Polynomial's `scripts/` and `tests/` that use removed names

From a search for `'probe_derivatives'` (the kind), `.probe_derivatives(`, `probe_derivatives_kind`,
`dense_probe_derivatives`, `least_squares_problem`, `_geometry_ops`, `chunk_size`, `val_sample`, `val_data`,
`optimizers.padded_start`, and the moved modules `t3toolbox.backend.{fitting, fv_conversions, fv_operations,
optimizers, ranks, sampling_derivatives, tv_operations}` and `t3toolbox.corewise` (now under
`backend/algebra/`, `backend/optimization/`, `backend/base/corewise.py`): 27 Python files and one README.

scripts: `b01_backend_bench`, `d05_darcy_fit_assess`, `d06_level_diagnostics`, `d07_curvature_dispersion`,
`d08_profile_ops`, `d09_slot_tables`, `d10_darcy_o01_fit`, `d11_profile_ops`, `e01_eigen_fit`, `g01_g0_common`,
`g04_start_frames`, `g05_cone_ladder`, `g06_aligned_frame`, `g06b_movement_diag`, `g06c_cycle_repro`,
`g06d_cycle_minimal`, `h01_hessian_playground`, `n01_deq_compress`, `o01_ot_fit`, `s00b_toy_sharing`, `s05_fit`,
`w03_switch_benchmark`, `x01_backend_divergence_probe`, `x02_top_order_comparison`, `x06_hessian_fd_probe`,
`x07_hessian_free_newton` (`.py`), and `w03_README.md`.

tests: `test_jets_identities.py`. (`test_fitting_recovery.py` and `test_fitting_selection.py` break only through
`fitting.py`, and pass their calls through `_newton_fit` in a form the port keeps.)

The search finds names, not signatures: a script calling a surviving name with a changed signature is not in it.

## What the new interface looks like from the consumer's side

Wrong or missing in the library:

- **`t3toolbox.__version__` still says `2026.5.0` on this branch** (`pyproject.toml:14`). A benchmark that
  records the version will label both arms 2026.5.0. Worth bumping, or recording the commit, before Part 2.
- **No one-call scoring in derivative form.** `X.probe_derivatives(ww, pp, J)` became three calls
  (`affine_jet`, `probe(order=)`, `probe_taylor_to_derivatives`). Each is in `t3toolbox.fitting`, so nothing
  had to come from the backend, but every consumer with derivative data will write this same line.
  Whether that is "missing" or "fine as is" is a design call; it is the one place the port felt longer.

Just different, and worth knowing:

- **The `k!` sits in two places, and only one is silent when wrong.** The data are divided by `k!`, the
  block weight multiplied by `k!`. `prepare_probe_derivative_data` does both together, and the port uses
  only it. The easy mistake is a weight computed from derivative data (as T3Polynomial's `per_order_weights`
  and `per_block_weights` are) passed straight as `block_weight` beside Taylor data: slot `k` is then
  under-weighted by `k!` (`k!²` in the objective, 36 at `J = 3`), with no error. Nothing in the library can
  catch it: it does not know which coordinates a weight was chosen in.
- **The weight's misfit is unchanged by the conversion**: `weight × residual` is the same number in either
  coordinates, so the objective, `g0norm`, the per-block relative errors in the display table, and
  T3Polynomial's own `weighted_misfit` all mean what they did. Only raw residual and data arrays differ.
- **A bare per-slot weight `(J+1,)` is refused**: a block weight has exactly the shape `(d, J+1)`. The tiling
  is one line and the error is loud.
- **The validation batch is built by hand**: `prepare_probe_derivative_data` converts the validation data,
  but the second `LeastSquaresBatch` (with the block weight repeated) and its second `.pack(N=)` are the
  caller's. Five lines; it reads as plumbing.
- **Two widths to keep in step on the uniform path**: `from_t3(X0)` chooses `N`, and the batch is packed
  separately. Packing at `N=ux0.N` is safe; the defaults happen to agree here (`N` = largest mode size, 7).
- `order` is the tuple `(J,)`, and `J = 0` is `(0,)`, not `()`; both work and nothing needed special-casing.
- `chunk_size` raises `TypeError` rather than being ignored, so every script passing it fails loudly.

## Speed and memory as seen (no comparison with 2026.5.0)

- `'uniform_jax'` on CPU is 2 to 3 times slower than ragged here (49 s against 16 s for the uniform ladder),
  mostly compilation: 21 s for the first adaptive level, where ragged takes 2 s. T3Polynomial's own
  docstring says the same of 2026.5.0 on CPU; it is not new.
- `'uniform'` (numpy) is within 1.5 times of ragged.
- Memory was not measured; at this size (W = 160) it is not visible. Chunking is gone until Part 2, so
  the Darcy sizes on `'uniform_jax'` are where to look first.

## Not done

- No benchmark against 2026.5.0, and no memory measurement of a per-sample weight as a full weight
  (the old checklist's item 4). T3Polynomial's weights here are all block weights.
- Its scripts were not converted or run; the list above gives their names only.
- The dead cell at `J = degree` (a block of weight exactly 0, which should drop out) is not exercised:
  the toy runs at `J = 3 < degree = 4`, where every cell is live. A zero block weight stays zero after the
  `k!` (it is a product), so it should hold, but it was not run.
- `sharing=` and `selection='forward_summed_reverse'` were not run; they do not touch the replaced calls.
- The research repository was not scanned.
