# Dry port of T3Polynomial, run again (U1 piece H, 2026-12-21)

`dry_port.py` runs T3Polynomial's main fit through this branch, changing neither repository; how to run it is in its
docstring, one backend per run. `output.txt` is the record (T3Polynomial at dbda0de). The first port, 2026-12-08, is
`dev/archive/dry_port_t3polynomial_2026-12-08/`.

**Result.** All checks pass on `ragged`, `uniform` and `uniform_jax`: the recovery criterion of T3Polynomial's own test,
the stats it reads, the padded start, the cone reference, the exact Hessian, the display, jet order 0, and `mc_sgd` with a
draw. The numbers are those of 2026-12-08 to the digits printed, but for the adaptive ladder's second level on
`uniform_jax` (12 Newton steps where it took 9; float32), whose misfits agree to about 1%.

**What the consumer writes now**

| 2026-12-08 | Now |
|---|---|
| `LeastSquaresBatch('probe', order, ...)`, `newton_cg(geom, LeastSquaresOracle(), batch, x0)` | `ProbeBatch(order, ...)`, `newton_cg(MANIFOLD, batch, x0)` |
| `UNIFORM_MANIFOLD`, `shared_geometry.shared` | `MANIFOLD`, `shared(MANIFOLD, ...)` on both layers |
| `newton_cg(padded_from=x_old)` | `padded_start(...)`, then `newton_cg(..., start_base_point=start)` |
| `newton_cg(g0_reference='cone')` | `padded_start` from the zero tensor, `local_model` there, the norm of its Riesz gradient, `g0norm_newton=` |

**Still true from the first run:** the `k!` hazard of a weight chosen on derivative data; no one-call scoring in derivative
form; the validation batch built by hand; `uniform_jax` on CPU is slower than ragged, mostly compilation. **New:** the cone
reference is six lines for the consumer where it was an option.
