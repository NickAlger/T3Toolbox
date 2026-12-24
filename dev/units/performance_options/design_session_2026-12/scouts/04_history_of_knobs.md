# History of knobs, dials, policies, measurements and lessons

Scouted 2026-12-23, `graded-messages` at 8417861b2. Read only; nothing was run or re-measured, and "code exists" was checked by grep only.

**Sources.** Paths under `dev/archive/graded_messages_2026-12-05/` are abbreviated: EP = EXECUTION_PLANS, EV = EVALUATOR, DR = DESIGN_AFTER_REVIEW, RD n = REVIEW_DECISIONS entry n, TD = TARGET_DECISIONS (row, or :line), GR = its README, BENCH = implementation/bench/README. Others: CO n = `dev/units/performance_options/carried_over.md` item n (the list you have); H8 = `dev/archive/handoff_2026-08-20_pre-2026.1.0.md`; CSP = `dev/archive/contractions_sharding_plan.md`; FND = `a separate research repo (maintainer-local)/tensor/t3_jet_benchmarks/findings.md`; T3P = `<the consumer repository>`. FND and T3P are outside your source list, but they hold **the only GPU measurements I found**.

**Firmness.** FIRM = recorded as decided by Nick, with his words where the notes have them. LEAN = he said so, or the notes call it a lean. CLAUDE = a proposal or reading by Claude. A "decided" with no quoted words is marked "(no words recorded)".

**NEW** = not in CO 1-39, 4e or A15. **DETAIL** = listed there, with more here.

## Inventory

### A. Loops over samples: chunks, nesting, holding

| Knob / idea | Choices | Trades | Who said what | Measurement, conditions, limits | Code today |
|---|---|---|---|---|---|
| Chunk over `W` (CO 10) | none; scan over named sample axes; nested | memory against loop overhead | FIRM: scan inside the program, no executor, axes as a tuple (RD 1, 2 "LOCKED IN") | `sweep_blocks.py`, jax, 2-core CPU, 2026-11-14. d8 r32 n16 W16384: all at once 68 ms, blocks of 1024 51 ms, 16 95 ms. d8 r128 W4096: 194 / 179 / 864 ms. d8 r8: any blocking slower. EP: "must not set defaults" | gone from the library; scripts need v2026.5.0 |
| Nested scans, each with a `hold` DETAIL | ordered tuple, outermost first | outer bounds lifetimes between stages; inner bounds scratch inside one | FIRM (RD 2) | `levels_jax_check.py`, 4 virtual CPU devices: agreement to 1e-15; traced program 962 against 963 lines for 4 or 64 blocks; XLA scratch 7.25 / 1.05 / 0.13 MB for 4096 / 512 / 64 samples. No GPU, eager jax, compile time, exact Hessian or apply | prototype only |
| Different chunking per operation NEW (as a stated wish) | reshape the same data differently; per-operation scan axes | each stage at its own best width | FIRM (Nick's words confirming 5.2, TD:2057-2065): "The chunk sizes are decided outside: the user reshapes W batches and tells the engine which batches to chunk over for which operations through the Plan." Also: "The user can achieve an unchunked scan by reshaping so the effective chunk size is 1." | none | none |
| Hold (between calls; per chunk) (CO 3) | any set of variable names | memory growing with `W`, against work | "a lean, not a decision: prefer larger outer blocks over more caching", "sees arguments for both" (GR). Two default hold lists were discussed; see (e) | mockup, numpy, W=4096: holding the frame sweep 2.97 MB; with blocks of 128 it is most of the 3.87 MB total. By contraction count, holding saves about 1/7 of an order-0 GN product (EV) | `_HOLD_LIST = ('xi','mu','nu','eta','r')`, fixed, `optimization/fitting.py:98` |
| **Store or recompute the right context** NEW as a knob | probe: must store; apply, entries: either | 2x compute for half the `W` memory | Nick prefers low memory even at 2x compute (paraphrase, memory note `prefer-low-memory-over-compute`); shipped as the choice, `docs/contributor/fitting_internals.md` "Store or recompute" | motivated by real out-of-memory on a 40 GB A100, worst for minibatched Newton-CG; no figure recorded beyond "exactly 2x less" | recompute is built in, no switch |
| Scan over `K` (tangent stack) NEW | one tangent at a time; batched | memory linear in `K` | CLAUDE (FND, "deta memory") | r128 W32000 order 5, `memory_analysis`, uniform: K=1 9.1 GB, K=2 17.9, K=4 31.3. Run time (CPU, r50 W3000): the scanned form is 1.5-1.8x faster at K=1 but 0.60-0.68x at K=4 | none |
| Pad the last chunk (CO 31, 35) | padded; remainder run separately | compiles, peak | FIRM that the user pads (RD 1). Zero vectors are inert for apply and probe; entries need a mask, "gives me pause" | entries without the mask wrong by 40% (RD 1) | none |

### B. Sites, orders, contraction order

| Knob / idea | Choices | Trades | Who said what | Measurement, conditions, limits | Code today |
|---|---|---|---|---|---|
| Sites (CO 1) DETAIL | one at a time; all at once; per variable | scratch times `d`, against time | per-variable option decided 2026-11-14 (RD 4), reopened as 5.3. For Part 1: "Let's do the xmap style one (less memory) temporarily. This must be revisited in Part 2." (TD:352). CLAUDE's accounting: vectorize any step that is not memory-binding; scanning the hungriest step allows a chunk `d` times larger, so sweeps get `d` times wider (RD 4) | `eta_axes.py`, jit, 2-core CPU. d8 r32 n16 o5 W4096: scanned 84 ms / 20 MB, vectorized 176 ms / 148 MB. d8 r8 W256: a tie. No GPU | `xmap`, one at a time |
| Orders (`over_orders`, CO 8) | scan (default); loop | memory and program size, against possible fusion | FIRM: "two options, controllable by the user through the Plan abstraction ... The scan is the default. In the plentiful memory regime, I can imagine jax's jit compiler may find optimizations which increase speed,if it can see the whole loop." (RD 48) | `eta` at r128 W32000, uniform, compile-only: 4.4-4.6 GB flat, against 64-129 GB dense (14-28x). A Python loop under jit gave 1.1-1.2x, not the 6x predicted. Scan about 1.5x faster than dense under jit, about 2x slower on numpy. Small jitted problems pay about 1.6x (CHANGELOG, 2026.3.0) | exists, `contractions.py` |
| Order inside a term (CO 2) DETAIL | operand-pair order; per term or per use | time, intermediates | FIRM that it is in the plan: "The user must be able to specify the contraction ordering and tune it on their problem. We should also provide helper functions to choose good contraction orderings." (RD 78). Granularity: "I'm a bit unclear" (RD 80). Helper criteria: bounding intermediate memory "is a good one"; "the ideal is to actually do some test contractions and measure them" (TD:1874-1878) | `order_numpy.py`, eager numpy, 2-core CPU, W4096. (r64, n8): core-with-`mu` first 15 ms, core-with-`xi` first 52. (r8, n256): 93 against 3 ms. **The best order flips with r/n** | `contract` takes no path. Checked: numpy and jax accept explicit paths, spelled differently; groups do not interfere (RD 78, 79) |
| numpy 2-operand einsum: BLAS or not NEW | pass through; force a path | fixed 20-25 us, against BLAS | Nick, as paraphrased in CSP §8: numpy is not the performance path; the bar is "not doing something dumb". Low priority in `deferred_and_rejected.md` | laptop, 2026-07-15, `WCi,Cio->WCo` (C4, i=o=8): 0.1x at W=1, 1.8x at 64, 9x at 2048. Crossover depends on BLAS | passes through. Docstring still says "already BLAS" (false) |
| Size-blind numpy path NEW | shared-index greedy; count only contracted indices; size-aware | peak memory on numpy | CLAUDE; "no path-heuristic change should be inferred from these numbers alone" (`OPEN_QUESTION_contractions_architecture...:134-150`) | 8 of 47 strings improve, 2 get worse; peak elements 42.3M to 5.8M (2026-07-16; mostly dense `trs` strings, since deleted) | greedy still there |

### C. Compilation

| Knob / idea | Choices | Trades | Who said what | Measurement, conditions, limits | Code today |
|---|---|---|---|---|---|
| Which phases are compiled (CO 11) DETAIL | build, gradient, CG, trial, stochastic step | compile time against eager dispatch | Five phases decided (RD 85); defaults open. Jit must be optional and off by default; asked for from the frontend; no global toggle (`jit_oo_handoff.md`, "Constraints ... (Nick)") | see next row | `use_jit` jits only CG in `newton_cg` |
| **Compilation share of GPU runs** NEW | | compile against run | "Measure at the target scale; don't extrapolate" (T3P `docs/gpu_runs_2026_11.md`) | **(1)** A100 40 GB, 2026-08-27, W=9,500, order 3, shape about (57,57,57,57,60): cold minus warm call 46.2 s at rank 24, 52.7 s at rank 40; "45-70%" of the run. Box shared. **(2)** RTX PRO 6000, 2026-11-01, 10x100: 72% (301 of 418 s), 300-380 compilations per level, growing with rank (cause untested: autotuning or unrolling). **(3)** Same card, 20 points x 1000 directions, ranks to 50: 14% overall, 7-20% at the large levels, about 105 s per level | old kernels; profile scripts are in T3P |
| Compile budget NEW | | | Nick, 2026-08-21: once per fitting run acceptable; per gradient step at fixed rank unacceptable; per Newton step "undesirable but acceptable for now"; per rank change forced (`scan_body_plan...:162, 211`). 2026-11-10: a small fixed number inside a loop tolerable, repeated recompiles inside a loop never (`aligned_padded_frame_impl_plan...:605`). All paraphrased | eager jax with closure bodies: 19 compiles per Newton iteration, 3.56 s against 0.09 s; aborts after about 70 iterations on `vm.max_map_count` (`scan_body_principles.md`) | fixed by module-level bodies |
| Rank buckets / coarser ladder NEW as an alternative to 4e | run ranks 10, 20, 30...; pad to a bucket | selection granularity and warm starts, against compiles | Nick named it `rank_bucket` (2026-08-27) and found padding to max rank "too wasteful" (paraphrase). CLAUDE: with masks as the key, only equal rank structure avoids compiles, so coarsening the ladder works with no library change (T3P `dev/open_issues_2026_08_27.md` item 27) | estimate only: 5 compiles in place of 50 | traced masks (4e) are the other route |
| **jax persistent compile cache** NEW as a user option (4e mentions its effect only) | on; off | first run pays; repeats free | CLAUDE: "plausibly a larger practical saving"; "Untested here" (same item) | none. `scripts/remote_bootstrap.sh` sets it, but those runs did not use the script | outside the library |
| XLA autotune level NEW | XLA flag | compile time, kernel choice | CLAUDE, an open question (`gpu_runs_2026_11.md`) | none | none |
| Whole Newton loop as one program | | compile, no per-iteration timing | "not proposed"; evaluated and deferred (T3P `t3toolbox-upstream-notes.md` "Fully jitting"). `deferred_and_rejected.md` keeps it open, naming the display callback as the obstacle | host sync of a ready value 0.00-0.01 ms on A100; 95.7% of line searches accept the first trial (253 iterations), so jitting the backtracking buys little | none |

### D. Precision, layout, device

| Knob / idea | Choices | Trades | Who said what | Measurement, conditions, limits | Code today |
|---|---|---|---|---|---|
| Float precision (CO 31) DETAIL | float32; float64; matmul precision | memory, speed, accuracy | FIRM, for mixed inputs: "low precision takes precedence over high prececision" (TD 5.6). A policy was never discussed | RTX PRO 6000, 10x100, exact Hessian: 375 s against 418-450 s; without compiling 76 against 117 s; accuracy the same within run noise. jax's default float32 matmul there is TF32, so `highest` was set. Data-limited fit, so not settled for accurate ones | a float32 numpy fit still returned float64 when last checked (`deferred_and_rejected.md`, "to re-check") |
| Ragged or uniform; CPU or GPU NEW as a user choice | | | Both layouts are fixed inputs (TD 1.2) | CPU: uniform 1.2-3.4x slower on `gn_hessian`, growing with rank (boundary bonds padded from 1 to r). A100 (W=9,500, rank 40): product 124 ms against 74.7 s ragged on a shared 96-core host (600x); retraction only 3x. Toy (W=216): GPU overtakes near rank 8 | layouts exist; numbers are from old kernels |
| Sharding over `W` (CO 7) DETAIL | `shard_map`; a separate sharded axis that no scan names | one all-reduce per product | FIRM that shardability in `W` is a library concern (CSP §7, 2026-07-15). Scope postponed (2026-07-16) | scanning a sharded axis under plain jit: 12 all-gathers; either clean arrangement: 0 (4 virtual CPU devices). Padding must be to chunk size times shards (RD 1) | `contract` is shardable on any axis, tested (`tests/test_contractions_sharding.py`); nothing shards a fit |

### E. Algorithm choices

| Knob / idea | Choices | Who said what | Measurement | Code today |
|---|---|---|---|---|
| Fused GN product for probe (CO 21) | through `Jp`; Gram matrices | CLAUDE | correct to 5e-16; not timed | none |
| Residual sweep held in exact mode (CO 3) | want `xi~, mu~, nu~` with the gradient | EV | +60% of resident jets for 10-15% of the two-hole | recomputed |
| `xi` once per sharing group NEW | | "low priority and not worth it at this time" (GR, paraphrase) | 240 to 96 bytes per sample at a toy point | parked |
| Retraction cost NEW | skip orthogonalization; values-only SVD; skip unused spectra | CLAUDE, for Nick to judge (T3P upstream notes, 2026-07-15) | 55-144 ms on A100 at ranks 10-40, at most 4% of a level | not checked today |

### F. Policies and measuring

| Policy | Idea | Who said what | Limits recorded |
|---|---|---|---|
| `current` | reproduce today's choices; default | CLAUDE (EP) | "today" now has no chunking |
| `balance` | scratch comparable to what is resident | Nick's design decision of 2026-07-16 (H8, no words recorded): the default then, still in 2026.5.0 | has no anchor once nothing is held (EP) |
| `fill(fraction)` | spend a budget in a stated priority order | "not the preferred sizing rule", but to be thought through (GR, paraphrase) | does not say what to spend memory on; "available" is unclear under jax preallocation; overshoot is a crash and undershoot costs little; silent on discrete choices; sizes must be quantized |
| `max_chunk_size_within` | absolute byte budget | the opt-in alternative (H8) | see (a) |
| `measure` | time a few candidates on one small block | Nick, 2026-12-20: "a measurement tool which automatically tunes the options based on measurements" will be "Another big part of this unit". EP had asked whether it was "wanted at all" | results are machine-dependent; memo keyed on the problem's signature |
| fewest flops | | he distrusts it; see (b) | |

**Items on your list with nothing to add here:** CO 4e, 26, 31 (accumulator precision, holding in host memory), and Claude's unconfirmed reading of an order with jets (TD:1895-1912). Small NEW ideas, unmeasured or parked: contracting tied Tucker modes once per group (parked with `xi` per group); exploiting structured `K` stacks ("an open idea"); chunking over `C` (Nick wanted the reducer kept general for this, FND slice 5); evaluating trial points through their frames (EV).

**Measuring lessons.** Use `block_until_ready` around each timing, since jax's async dispatch otherwise times the enqueue. The GPU is not bit-reproducible, so an A/B needs run-to-run noise as its yardstick. Machine contention once turned a 2.9x gap into 15x (CPU attribution §5). An analytic memory formula was about 20x off (H8). An isolated kernel's memory misjudges the running program by 1.5x under to 4x over (v2026.5.0 docstring of `_assembly_per_row_bytes`). `newton_cg(timing=True)` exists and splits compile from run time, a ready input to `measure`; its overhead was within noise (-1.4% to +3.1% on A100).

## (a) Chunking and automatic sizing in 2026.5.0

**What was chunked.** Only the two gradient assemblies of the probe-derivative transpose, and the exact Hessian's two-hole. The jets handed to them still existed for all samples. It limited memory only on uniform cores with jax and with the samples summed.

**How.** `_wchunked_sum` ran chunk 0, then a `lax.scan` over dynamic slices, then the remainder as a separate static slice. Default `chunk_size` was 100 in the backend and `'auto'` in the optimizers.

**Sizing.** `_chunk_slope` compiled the real transpose, without allocating, at chunk sizes 128 and 256 with W=1024. It took the difference in XLA's `temp_size_in_bytes`, per sample. `estimate_chunk_size` divided the analytic bytes of the resident jets by that slope (balance); `max_chunk_size_within` divided a byte budget by it. Both divided `W` by `n_shards` and capped at `W`. Results were cached by shape and the docs said about 2 s.

**Sharding.** The docs gave a hand-written recipe: `shard_map` over `W`, chunk the local shard, then `psum`; `check_vma=False` was needed. Trap: a globally sharded array under plain `jit` makes the dynamic slice all-gather the whole `W` axis on every device.

**What went wrong**

| Problem | Evidence |
|---|---|
| `'auto'` compiled programs on every `newton_cg` call at new shapes, so at every level, even on numpy | 4 compiles when measured (v2026.2.0, isolated kernels). By my reading, 2026.5.0 compiles 2, or 4 for `'exact'`, but of the whole transpose. About 0.8 s per solve on CPU (at rank 4, nearly the whole ragged/uniform gap); a T3P GPU ladder went from 572 to 473 s without it; T3P then passed `chunk_size=None` everywhere |
| Overshoot: on current XLA the remainder is allocated on top of a full chunk | about 2x over budget (`handoff_2026-12-05...:462`) |
| Two full chunks save nothing: XLA removes a one-trip scan | W=200, chunk 100: 39.6 MiB against 42.8 dense; three chunks: 21.5 (`review_2026-08-22/lanes/R6.md`) |
| The first version padded, reshaped and used `moveaxis`, copying the operand | N=10000: 91.4 GB chunked against 51.9 dense; slicing in place gave 1.6 GB. Nick found the cause (FND) |
| The slope depends on the jaxlib release | 5-15x between 0.4.30 and current |
| After the 2026.3.0 recurrences, balance usually returned the whole `W` | docs/chunking.md: `'auto'` "does not chunk" in the usual case |
| Only one operation was sized | "an estimator is told which calls it must serve, sizes for the worst of them" (RD 9) |

**For the new design.** Pad-and-reshape is again the plan (RD 1). The copy above came from `moveaxis`, and whether XLA copies on a plain reshape is recorded as untested (RD 2).

The mechanism was deleted on 2026-11-25 (282b46a95). It works only on a v2026.5.0 checkout.

## (b) "Minimizing flops was slower"

The record supports Nick's "about 50x", for one specific case.

- **Origin:** commit 1e2eea55c, 2026-06-20, numpy only. `np.einsum(optimize=True)` was "~10-55x slower" than forced pairwise steps on the four-operand jet contractions with the dense binomial tensor `trs`. End to end, forcing pairwise steps made derivative forward and transpose 11-19x faster (probe transpose 475 to 25 ms). Sizes are not recorded.
- **Re-measured** 2026-07-15 (CSP §8): the four-operand `trs` string 160 ms against 7.4 ms, 22x. Three-operand strings only 1.3-1.6x. The note calls this "Nick's 50x, confirmed in kind".
- **Cause, as recorded:** not a bad order as such. On a tie in flops, numpy keeps one multi-operand `c_einsum` loop, which skips BLAS. A bare einsum was "just as bad".
- **jax:** one big einsum with no path beat forced pairwise steps. No figures recorded.
- **Those strings no longer exist:** dense `trs` left production in 2026.3.0.

Two later measurements complicate the lesson (2026-11-21, numpy, laptop, BENCH):

- numpy's `optimize='greedy'` on the engine's three-operand steps was 5-8x worse.
- The fix that made the engine 2-3x **faster** than the old kernels picked, among the three *pairwise* orders, the one with the **fewest flops** (`bench_order3_probe.py`, `choose`). The library's size-blind path was the slow one, at 3.6x the flops in one representative step.

So the notes support this: flops mislead when they decide *whether* to split into BLAS steps; among pairwise orders at large sizes, fewest flops did well in the cases tried. That synthesis is mine, not recorded. Another case where fewer flops did not mean less time: the recurrence for `mu` was 1.9-4.9x faster on numpy but 0.47-1.01x under jax at r=20, W=500 (FND).

## (c) What Nick has required of the interface

| Requirement | Firmness | Source |
|---|---|---|
| Framework giving users control, not one fixed approach | FIRM, "stated more than once" | GR; TD 0.6 |
| No decisions from small-scale or CPU timings; target is many GPUs | FIRM: "We cannot base architectural decisions on small scale microbenchmarks on a cpu." (2026-12-14) | memory note `perf-reasoning-and-user-options`; TD 0.6 |
| A performance option "changes how the computation is carried out and never what is computed" | FIRM | TD 2.9, "The two parts" |
| Usable from a consumer without rewriting the optimizers or changing T3Toolbox | FIRM | GR; TD 0.4 |
| No executor; the loop is a scan inside the program | FIRM | RD 1 |
| The user pads and reshapes, the operation never does; the library gives helpers; chunk sizes are array shapes | FIRM | RD 1; TD 7.4; TD:2057 |
| Scanned axes by index, not a count | FIRM, with reasons | RD 1 |
| Contraction order settable and tunable, with helpers | FIRM (2026-11-16; again 2026-12-20) | RD 78; reorganisation answers, 1 |
| An automatic measuring and tuning tool | stated intention, 2026-12-20 | same |
| Site vectorization as a user option | stated expectation, 2026-12-11 | memory note `part2-vectorize-over-sites` |
| A plan has a default, so a `LocalModel` can be built without learning plans | decided (no words recorded); its location reopened | RD 3; TD 7.3 |
| Threading the plan through about 25 optimizer functions is "too much" | stated; later labelled a cost-of-change reason | RD 3; TD 7.3 |
| A plan or chunk size is conceptually a solver parameter | a reservation, not a decision | RD 3; GR |
| No global or ambient toggles | FIRM, said of jit | `jit_oo_handoff.md`; `deferred_and_rejected.md` |
| No loss of performance against the old kernels; overhead on microbenchmarks acceptable, a limit at scale not | FIRM; second half is a paraphrase | GR; TD:943 |
| Record the chosen plan with each run | **CLAUDE's**, in EP; no sign Nick ruled on it | EP "Policies" |

## (d) Rejected or withdrawn

| Idea | Why | By |
|---|---|---|
| Executor field, host loop as an equal option | the scan replaces it; host loop only for numpy and streamed data | Nick, RD 1 |
| Chunk sizes as plan fields | array shapes keep compile keys structural | RD 1 |
| Dense all-orders products (`Plan.orders='vectorized'`) | the `trs` form again; memory | RD 4, still excluded by 2.9 |
| "No option for contraction order" | reversed | Nick, RD 78 |
| Global jit toggle | the bar is very high | Nick |
| Padding to maximum rank | too wasteful; maximum unknown | Nick, T3P item 27 |
| Choosing the mask mechanism for performance | "there is no rule"; one elementwise pass either way; selection would accept traced masks | Nick, 2026-12-06 |

## (e) Contradictions between notes

1. **Where the plan lives:** "passed to every call and bound to nothing", per EP's banner → on `LocalModel` (RD 3) → reopened (TD 7.3). `LocalModel` has since moved.
2. **Contraction order:** "no association option" (RD 4, RD 9) → must be in the plan (RD 78). The later one wins.
3. **Loop over orders:** no option (RD 4) → two options (RD 48). The later one wins.
4. **What is held by default:** lean, with `r` only in exact mode (RD 9, "chosen by the maintainer") against Part 1's sweep plus `r` always. DR §10.1 flags the lean choice as hurried; reopened as 7.2.
5. **Chunking granularity:** EP (Claude) argues that sizes per operation "add knobs without adding capability"; Nick's own statement says "for which operations".
6. **What chunking off costs:** CO says T3Polynomial's uniform fits "did chunk" under the default; TD:139 says its scripts, GPU benchmark included, ran with chunking off. RD 96 reconciles them: the module default was `'auto'`, the scripts passed `None`. The 20x1000 run finished unchunked on 96 GB with "no memory problems".
7. **Jit more, or less?** `deferred_and_rejected.md` calls the per-iteration syncs "noise on a CPU, not on a GPU"; the A100 profile found them negligible and compilation dominant, so jitting more could be worse. The larger run shows compilation fading (14%). All predate the engine.
8. **"2-operand contractions are already BLAS"** (`contractions.py` docstring) against CSP §8, which measured that they are not on numpy.
9. **"Fill memory":** "not the preferred sizing rule" (GR), while his current message lists maximizing memory use as one idea. Worth asking; it may only be a candidate.
10. **Flops:** distrusted in general, yet the best engine fix so far was chosen by flop count (b).

## Not checked

- No measurement was repeated. No GPU figure for the present engine was found.
- The visible part of Nick's current message has its middle removed, so his own list of knobs may contain more.
- TD, PART1_PLAN and the logs were grepped or read in part; PROPOSAL, API_IMPACT, WORKED_EXAMPLE and the review files were not read.
- T3P and the research repository were read only where keyword searches led: not the switch-benchmark data, nor the notes on batched probes.
- Whether the retraction still wastes the SVD work described in E, and whether float32 numpy fits still return float64.
