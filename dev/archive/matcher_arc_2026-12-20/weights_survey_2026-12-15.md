# How the weights for fitting are handled: a survey

_2026-12-15. The report of a read-only agent, asked by the maintainer at check-in 3 (his caveat to the rule on stacks within one object). Saved as returned. Its scripts were in a scratch folder that a reboot clears._

## Answer

**Mixing and matching exists, it is used, and most of it has a mathematical meaning.** But it is not between "broadcast weights" and "full weights" as two rival forms. Fitting has two weights that **multiply**, `M = γ·block_weight²·full_weight²` (`backend/sampling/jets.py:56-66`):

- **Block weight**: one number per block, an exact shape: `(d,)+F` for probe, `F` for apply, `()` for entries. It has no stack axes and no mode-space axis. Equalization (`equalizing_weight`), per-mode noise weights and derivative `k!` factors all produce it. This is the maintainer's "broadcast over the modes, built by scaling and equalization".
- **Full weight**: shaped like `z`, i.e. `F+W+C+(N_i,)` per mode for probe, `F+W+C` for apply, `W+C` for entries. **Each `W` and `C` axis may independently be its size or 1.** The jet, mode and edge axes are exact, and it never has a `K` axis. This is "individual scaling of individual components in each mode's space".

The two problems with a rule of "either broadcast or full":
1. The two weights are used **together**. Tests do it, and the docs recommend it (a relative full weight beside the `k!` block weight, `jets.py:70-75`).
2. The documented typical full weight is itself a mixture: full on the mode-space axis and broadcast over samples, `F+(1,)*len(W)+(1,)*len(C)+(N_i,)` (`jets.py:66`, `packing.py:814`).

**`T3Weights` / `T3FrameWeights` play no part in fitting** (read). Nothing in `t3toolbox/fitting.py`, `optimizers.py` or `backend/optimization/` refers to them. Their only planned consumer, a `SingularValueRegularizer`, is not built (`docs/weighting.md:216-224`; the only regularizers are `Regularizer` and `IdentityRegularizer`, `regularization.py:57,77`). Their shapes are `C+(rank,)` per edge, with the `C` stack equal to the frame's (`weighting.md:136-155`). So the maintainer's description fits the two fitting weights only.

## 1. Shapes accepted today

| Weight | Axes | Rule | Where (read) |
|---|---|---|---|
| block | `(d,)+F` / `F` / `()` | exact; a tuple or list is a TypeError; no broadcasting at all | `jets.py:383-402` `_read_block_weight` |
| full, jet axes `F` | exact | | `jets.py:423-443`; `packing.py:882-948` `_check_against_z` |
| full, `W` | each axis its size or 1, independently | | `packing.py:689-691`, `:938-939` |
| full, `K` | absent (the engine inserts it, `sampling_steps.py:905-915`) | | `packing.py:905` |
| full, `C` | each axis its size or 1 | | same |
| full, edge `(N_i,)` | exact: an edge of 1 is refused | | `packing.py:903-904` |
| full, rank | exact: no dropped axes; a bare number only when `W+C=()` | | `packing.py:938` |
| full, probe modes | the `d` arrays must share one pattern of 1s | | `packing.py:942-948` |

These rules are enforced in three places: the checkers (`check_*_full_weight`, `packing.py:805-879`), the engine (`sampling_variables.py:1442-1458`, `:2733-2735`) and `LeastSquaresBatch.check`.

## 2. Which combinations are accepted (ran: `s1.py`, `s2.py`)

| Full weight (probe, `W=(7,)`, `C=(2,)`) | Verdict |
|---|---|
| W full, C full / W full, C=1 / W=1, C full / W=1, C=1 | accepted |
| edge of 1 (per sample, constant over the mode space) | refused (ValueError) |
| `W` axis dropped; only `(N,)` | refused (rank) |
| modes with different 1-patterns | refused by the checker and the frontend; **accepted** by `jets.probe_data_metric` |
| with a `K` axis | refused |
| apply full weight `2.0` with `W=(7,)` | refused; `(1,)` accepted |
| block weight `(1,3)` or `(3,)` when `(3,3)` is due; a scalar for probe | refused |
| block weight and full weight together | accepted |

For every accepted mixture, the objective of a stacked (`C=(2,)`) fit through `local_model(COREWISE, …)` equalled a hand-written `½Σ(b·broadcast(f)·(z−y))²` for each base point. The packed uniform path gave the same with a W=1, C=1 weight. So an accepted mixture computes exactly what broadcasting means (ran).

## 3. Which combinations are used

**Library code** (read):
- Every weight the library itself constructs is a **block** weight: `equalizing_weight` (`data_preparation.py:307-367`), `prepare_{probe,apply}_derivative_data` and `derivative_block_weight_to_taylor` (`jets.py:548-590`).
- No library function constructs a full weight.
- `LeastSquaresBatch.take` keeps a W=1 axis when it draws a minibatch (`backend/optimization/fitting.py:548-563`).

**Examples** (read):
- 6 batches with `block_weight`, across 5 files; **0 full weights**.
- 3 of the 5 files write a per-order block weight out over the modes with `np.tile(omega, (d, 1))`: `fit_shared_factors_jetted_probes.py:125`, `fit_probe_display.py:90`, `fit_hilbert_uniform_probe_derivatives_newton_cg.py:153`.

**Docs** (read): 7 `block_weight=` calls (6 in `fitting_and_optimization.md`, 1 in `numerical_contracts.md`); **0 full weights** in examples.

**Tests** (ran): I recorded every full weight passed to the rule check while running the 19 test files that mention `full_weight`. The run hit my 25-minute cap, so some files are partial (for example `test_uniform_fitting`, `test_type_patterns_named`). Counts are checks, then test functions.

| Pattern (outside the four rule-table files) | probe | apply | entries |
|---|---|---|---|
| all stacks full | 755 / 51 | 1796 / 37 | 256 / 21 |
| W full, C=1 | 88 / 2 | 63 / 1 | 21 / 1 |
| W=1, C full | 1 / 1 | 1 / 1 | 1 / 1 |
| W=1 (unstacked) | 2 / 1 | 2 / 1 | 2 / 1 |

The four rule-table files are `test_packing`, `test_data_metric`, `test_engine_data_space` and `test_oracle_data_space`. They also exercise mixtures within `W` (`W=(7,5)` with one axis of 1) and modes with differing patterns, as contract cases (`test_packing.py:605-618`).

Named mixture uses:
- W full, C=1: `test_curvature.py::test_stacked_with_a_full_weight_equals_per_element`.
- W=1, C full: `test_block_sums.py::test_shared_by_the_stack_and_by_the_samples`.
- W=1, edge full: `test_uniform_fitting.py:403` (read).
- Per sample, edge written out with `np.broadcast_to`: `test_optimizer_display.py:466` and `test_engine_data_space.py` "per sample, written out" (read).

## 4. Meaning of each mixture

| Mixture | Meaning and use |
|---|---|
| block × full | Clearly meaningful: equalize the blocks, then weight within them (relative misfit). |
| edge full, W=1 | The typical "per coordinate of a mode" weight: a diagonal metric on `V_i`, shared by every probe. |
| W full, edge constant | Per-probe noise (heteroscedastic samples). Meaningful, but it must be written out today. |
| W full, C=1 | One data set, many candidate models. Meaningful. |
| W=1, C full | A different weighting per model of a stack. Plausible but rare. |
| mixed within `W` | Meaningful only if `W` has structure (a grid of samples): weight per row. |
| modes with different patterns | Mathematically fine. The refusal is a packing **limitation**, not mathematics. |

## 5. The two candidate rules

**(a) `~W+~C` per group.** This is already the declared pattern: `PROBE_FULL_WEIGHT = 'ragged or uniform, len=d, elm_shape=F+~W+~C+(N[i],)'`, plus the apply and entries patterns (`sampling_types.py:97-99`).
- It refuses none of the uses found.
- It matches today's runtime rule except that the pattern **does not** impose one pattern across modes. I ran `match_types` and it accepted differing modes.

**(b) Two alternatives only.** "Broadcast" is today's block weight. "Full" means every `W` and `C` axis at full size, with the edge.
- It refuses the documented typical full weight (`jets.py:66`, `packing.py:814`, the doctest at `packing.py:826`).
- It refuses `test_uniform_fitting.py:403`, the `test_curvature` stacked case, both `test_block_sums` cases, the apply doctest `np.ones((1,))` (`packing.py:850`), and every W=1 or C=1 row of the rule tables.
- It refuses nothing in examples or docs.
- Users would have to materialize `N_i × W × C` weights where a `(N_i,)` table carries the information. That is contrary to the low-memory preference for W-scaling operations.

## 6. Mistakes and inconsistencies

1. **`docs/fitting_and_optimization.md` §4.6, lines 410-438, is stale** (read; the refusals were run). It describes right-aligned broadcasting of `ω` (`(order+1,)`, `(d,1)`), "extra rows ignored", and old entry points (`probe_model`, `topt 'probe_derivatives'`). Today the block weight is an exact shape, and `(d,)` at `F=(3,)` and `(1,3)` are refused. The doctests in that section use exact shapes, so they pass while the prose is wrong.
2. **`docs/weighting.md:15-19`** refers to "the optimizers' `weight=`". No such keyword exists: a grep for `weight=` in `t3toolbox` finds only `block_weight=` and `full_weight=`.
3. **The one-pattern-across-modes rule** is enforced by the checker and the engine (`packing.py:942-948`) but not by `jets._read_full_weight` / `probe_data_metric` (`jets.py:423-443`, `:484-485`) or by `PROBE_FULL_WEIGHT` (ran, both accepted). The metric computes the broadcast meaning correctly.
4. **Signature comments say "or a number"** for the apply and entries full weight (`packing.py:837`, `:858`; frontend `fitting.py:257-261`). A number is refused whenever `W+C≠()` (ran). The doctest at `packing.py:874` even shows the refusal.
5. **An asymmetry, not a bug:** a probe full weight that varies per sample but is constant over the mode space must be written out with `np.broadcast_to`, because the edge is "part of one measurement" (`packing.py:903-904`). Likewise, a per-order block weight shared by all modes must be tiled; three examples do this.

Scratch scripts are in `/tmp/claude-1000/s/175156383156/scratchpad/weights_survey/`: `s1.py` (checker verdicts), `s2.py` (objective against the reference, ragged and uniform), `s3.py` (type pattern), `fwrecord.py` and `analyze.py` (test census).
