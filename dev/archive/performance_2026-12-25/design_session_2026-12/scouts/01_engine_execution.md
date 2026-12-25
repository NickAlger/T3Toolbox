# Scout 01: how the sampling engine executes today

Read from the code on branch `graded-messages` (commit 8417861b2), 2026-12-23. `SV` = `t3toolbox/backend/sampling/sampling_variables.py`,
`ST` = `sampling_steps.py`, `CM` = `backend/base/common.py`, `CT` = `backend/base/contractions.py`, `FIT` = `backend/optimization/fitting.py`.
Marks: **[read]** read in the code; **[ran]** confirmed by a script in `scout/scripts/`; **[inferred]** my reasoning, not executed.
Timings are laptop CPU at toy sizes and are given only as per-call overhead floors, not as performance evidence.

## 1. The walk of one call

Every public sampling function is `match_types(...)` plus one call of `sampling_variables(kind, frame, sample, want, ...)` (e.g. `probing.py:104-108`).
The engine jits nothing, vmaps nothing and has no user-facing execution option. [read]

| Stage | Where | What happens |
|---|---|---|
| Facts and closure | `_closure_facts` SV:2118-2188 | `frame_form` gives layout (ragged/uniform) and call type (manifold/corewise) from container types and lengths; `present` = which of `y, centers, coordinates, core_directions` are not None, the call type, `held:Jp`, `held:JtJp_seed`, `incoming_right:dot`; then `_closure(kind, want, held_names, present)` |
| Closure | `_closure` SV:1052-1088, `lru_cache` | depth-first over `_GRAPHS[kind, call]`: for each name not held, the first row whose `needs <= present`, after its dependencies. Returns an ordered tuple of `Rule`s. Held names are leaves |
| Parse | `_parse_arguments` SV:2530-2581 | `match_types` on frame, sample, centers, directions, boundaries (twice on uniform) |
| Setting | `_read_setting` SV:1337-1382 | `d, order, F, F_in, W, C, K, sizes, masks, legs` as Python ints |
| Backend | SV:2981-2983 | `use_jax = tree_contains_jax(all inputs)`; `xnp, xmap, xscan = get_backend(uniform, use_jax)` |
| Inputs | SV:2985-3028 | open legs widened into `W`; uniform: every input and counted held variable masked (`xnp.where`); result dtype = lowest float precision among inputs read; cast; boundary start vectors built |
| Run | SV:3031-3037 | `form = 'scan' if uniform else 'loop'`; `for rule in rules: values[rule.name] = _run(...)` |
| Return | SV:3041-3053 | per name of `want`: uniform outputs masked again, legs moved out |

A `Rule` (SV:469-478) is `(name, step=(driver, step_name), reads, needs, carries_K, start)`: plain data. Graphs are built at import (SV:870-885):
probe 74 rows (manifold) / 55 (corewise), apply 66 / 47, entries 64 / 46. [ran]

Rules resolved for typical calls [ran, `s01_closures.py`]:

| Call | want / held | Rules | of which sweeps |
|---|---|---|---|
| `t3_probe` | `z` at a corewise point | 5: xi, mu, nu, eta, z | 2 |
| `t3_apply` / `t3_entries` | `z` | 3: xi, mu, z(whole) | 1 |
| `tv_probe` | `Jp`, coordinates | 9 | 4 |
| `tv_probe_transpose` | `JtJp`, held `JtJp_seed` | 11 | 4 |
| fit, first query | `f, g` (+ hold list) | 15 | 4 |
| Gauss-Newton product | `JtJp`, held xi, mu, nu, eta, r | 13 | 4 |
| same, nothing held | `JtJp` | 17 | 6 |
| exact Hessian product | `JtJp, Kp`, same held | 29 | 11 |
| corewise Hessian wrapper | `Kp`, held `w_tilde` | 17 | 8 |

### Drivers on the four modes (`_run`, SV:1887-1934)

| Driver | Ragged numpy | Ragged jax | Uniform numpy | Uniform jax |
|---|---|---|---|---|
| `site` (map over sites) | `ragged_map` CM:233: Python `for` over sites, tuple out | the same Python loop; each term an eager `jnp.einsum` | `numpy_map` CM:266: Python loop over `list(x)`, then `np.stack` | `jax_map` CM:305: `lax.scan(adapter(body), (), xs)`, sequential, outputs stacked on a leading `d` |
| `left`, `right` (sweep, d-1 steps) | `ragged_scan` CM:156: Python loop; start joined as a tuple | same | `numpy_scan` CM:201: Python loop, `np.stack`, then `np.concatenate` with the start | `jax.lax.scan(body, start, xs)` then `jnp.concatenate` with the start |
| `last`, `first` (the outgoing end) | one direct call of the sweep body on site -1 / 0 | same | same, times the end mask | same |
| `whole` | direct call on the tuple of d arrays (Python loop over modes in `_modes`, ST:871) | same | one array operation on the packed array | same |
| jets inside a term | `over_orders='loop'`: Python loop | `'loop'` | `'scan'` = `numpy_scan`, a Python loop | `'scan'` = `lax.scan` nested inside the site scan (m = 1, full partner only) |

What decides: only the layout of the frame and whether any input array is jax. No `vmap`, no `lax.map`, no `batch_size`; `jax_map` documents
that vmap is deliberately not offered (CM:321-323). So **on uniform jax the sites are scanned sequentially, also for site maps**. [read]

Sweep: the carry is one array `F+W+[K]+C+(r,)` (uniform: padded `r`, one shape at every site); the body returns `(new, (new,))`, so the whole chain
is stacked. A right sweep reverses its inputs by slicing (`arg[:0:-1]`), reverses the output (`[::-1]`) and appends the start (SV:1934); `reverse=True`
is not used. Every read of the rule, stores included, is sliced `arg[:-1]` as a scan input (SV:1931). [read]

Under a caller's `jax.jit`: ragged unrolls every site and every jet coefficient into the trace; uniform keeps one body per rule.
Traced program size for `f, g` (jaxpr equations, scan bodies counted once) [ran, `s04_jaxpr.py`]:

| | order () | order (2,) | order (4,) | order (1,1) |
|---|---|---|---|---|
| ragged d=3 / 6 / 12 | 128 / 260 / 524 | 575 / 1250 / 2600 | 769 / 1678 / - | 1009 / 2218 / - |
| uniform, any d | 150 | 295 | 295 | 511 |

## 2. Per-call Python work, caches, jit

| Cached | Key | Where |
|---|---|---|
| graphs | built at import | SV:870 |
| closure | `(kind, want, frozenset(held), frozenset(present))`, unbounded | SV:1052 |
| scan / map bodies | `(step_name, lens, order, form[, keep_W])`, unbounded | SV:1856, 1873 |
| `match_types` result | patterns + shapes + dtype kind + numpy/jax/traced; masks by `tobytes()`; LRU 4096 | `type_patterns.py:2490-2675` |
| contraction paths, expanded strings, jet roles, jet scan bodies | strings, shapes, jet sizes | CT:89, 347, 402, 669, 710, 750, 805 |
| `lax.map` adapter per body | weak dict | CM:294 |

Redone on every call [read]: the wrapper's own `match_types`; `packing._notes` (builds refusal sentences eagerly); `_closure_facts`; `frame_form`
(at least twice); `_families` (host mask arithmetic); `_read_setting`; shape checks of `y`, weights, held; the `tree_contains_jax` walk; masking of
every input, every counted held variable and every output on uniform (`xnp.where`, a new array each); `_cast`; start values.

Overhead floors at toy sizes (d=4, W=3, no jets) [ran, `s03_overhead.py`]: parse + closure + checks about 0.3-0.5 ms. Whole call: ragged numpy 5-7 ms,
eager ragged jax 30-35 ms, eager uniform jax 17 ms (roughly 15% of it `where` masking), under one `jax.jit` 0.3 ms. The eager cost is
per-term dispatch (50-70 `jet_contract` calls, or 11 separately compiled scans), not parsing.

**Static vs traced under a caller's jit** [read; uniform jit ran]. Static: `kind`, `want`, `order`, `sum_over_samples`, which optional arguments are
None, boundary words, the frame's container structure, the set of filled `held` slots (pytree aux, SV:1240-1245), every shape and dtype, the masks and
`shape` of a uniform frame (a traced mask raises, CM:816). Traced: all array values. All of the Python above runs once per trace.

**Eager jax does not recompile on each call** [ran, `s02`, `s07`]: bodies are memoized, so `lax.scan` hits jax's cache; a second identical call makes
zero `jet_contract` calls. Eager uniform jax is one XLA program per rule plus eager glue. A change of ranks at fixed padded widths reuses every
program (masks never enter a body: masking is outside the scans); a change of `W` recompiles all of them. Under a whole-call jit the masks are
trace constants, so a rank change recompiles. Eager ragged jax took 25 s on its first call in the toy case (one compile per distinct einsum shape [inferred]).

## 3. Memory

Shapes (`_shape`, SV:1468-1495; confirmed [ran, `s02`]). Ragged: per site `i`. Uniform: one array `(d,) +` the same with padded sizes. `[K]` only on
rows with `carries_K`.

| Family | Members | Shape at site i |
|---|---|---|
| leaves | xi, xi_dot, xi_U_dot | `F_leaf + W + [K] + C + (nD or nU,)`, `F_leaf = min(F_in, F)` |
| leaf adjoints | xi_tilde, xi_tilde_dot | `F + W + [K] + C + (nD,)` |
| bond chains | mu, nu, nu_L and their tilde, dot, tilde_dot | `F + W + [K] + C + (r,)` |
| trunks | eta, eta_D and grades | `F + W + [K] + C + (n,)`; `_top` nodes have `F_leaf` |
| values | z, r, w_tilde; Jp, JtJp_seed (K) | probe `F + W + [K] + C + (N_i,)` per mode; apply `F + W + [K] + C`; entries `W + [K] + C` |
| blocks | V_tilde, H_tilde, V_tilde_dot, H_tilde_dot, pairs g, JtJp, Kp | `[W if keep] + [K] + C + (n, N)` or `(r, n, r)` |
| sums | f, y_norm_sq `C`; Jp_norm_sq `K + C`; r_block_norm_sq, y_block_norm_sq `(d,) + F` (probe), `F`, `()` | |

For the probe kind the `N`-sized values dominate when `N >> r, n`: `w`, `y`, `z`, `r`, `w_tilde` (and `Jp`, `JtJp_seed` times `|K|`), each `d |F| |W| |C| N`.

Lifetimes [read]: `values` (SV:3018-3037) keeps every input, every held value and every computed variable until `sampling_variables` returns.
Nothing outside `want` is freed early. Eager (numpy or jax) peak = all closure variables + inputs + masked copies. Under jit XLA liveness decides.

Transients larger than any stored variable [inferred from the strings]: a three-operand term makes a pairwise intermediate of `S·n·r` or `S·r²`
(`S = |W||K||C|`), against `S·r` for the chain it produces; the `H` readouts make `S·r·n` before summing over `W`. A sweep on uniform holds the
stacked chain and its concatenated copy at once; a right sweep also the reversed inputs.

`K` is a plain einsum batch group: a stack of directions multiplies every dot and tilde variable by `|K|`, with no chunking. `sum_over_samples=False`
makes blocks `W` times larger; for entries the per-sample `V` block is dense `W x N x n` (ST:837-843).

## 4. Where W is reduced

| No W in the output | How W goes | Exact under chunk accumulation |
|---|---|---|
| `f`, `y_norm_sq`, `Jp_norm_sq` | `xnp.sum` over jets, W, edge (`_weighted_sum`, ST:936) | yes |
| `r_block_norm_sq`, `y_block_norm_sq` | `xnp.sum` over W, C, edge (ST:1199) | yes |
| blocks `V_tilde`, `H_tilde`, `V_tilde_dot`, `H_tilde_dot`, the `_Jp.` twins; so `g`, `JtJp`, `Kp` | `W` absent from the einsum output (`...->KCio`, `...->KCaib`) | yes |
| entries `V` block | scatter-add over samples (`np.add.at` / `.at[].add`, ST:844-849) | yes |

All are plain sums of per-sample terms, with no division by `|W|` in the engine (`jets._metric`). Checked numerically [ran, `s05`]: two chunks of `W`
summed reproduce `f, g, r_block_norm_sq, y_norm_sq, Jp_norm_sq, JtJp` to 1e-16 (probe with jets and both weights; entries). No operation couples
samples. Everything else keeps `W`: all leaves, chains, trunks, values, `JtJp_seed`, outgoing messages.

Note that a Gauss-Newton product needs `Jp` and `JtJp_seed` (both `W`-sized) only inside the call: a chunked `JtJp` never has to store them.

`W` is a group of axes everywhere (`setting.W` a tuple, `lens.W` its length; `W = (3, 2)` runs [ran]). It is an interior axis block: after `P`
(and after `d` on uniform), before `K`, `C` and the edge.

Open leg [read, ran]: the leg is run as extra sample axes, `inner.W = W + (r0,) + (rd,)` (SV:2986); the sample gets size-1 axes there, so leaves
are computed once (`~W` in the strings); `y`, weights and held values are moved in by `_legs_in` (SV:1830) and outputs moved out, summed or indexed
by `_legs_out` (SV:1754). Cost: a factor `r0·rd` on every sweep. With a leg open only values and sums may be held (SV:2968-2974).

## 5. The steps as shape classes

`ST` has 54 functions (helpers included); 30 contain contractions, at 94 call sites with 47 distinct strings, all literals at the call site. At most 3 operands.
`jet_contract` derives the per-coefficient string (P deleted from the operands taken one coefficient at a time) and `contract` expands groups to
einsum letters; both cached. [ran, regex over the file]

Sizes at one site: bonds `a, b`, Tucker `n`, mode `N`, `S = |W||K||C|` (K where carried).

| Class | Steps (terms per site) | Example | Leading flops | Pairwise orders: intermediate |
|---|---|---|---|---|
| A leaf, 2 operands | xi, xi_dot, xi_tilde, xi_tilde_dot (1 each) | `'PWo,Cio->PWCi'` | `S n N` | none |
| B value, 2 operands | z (1), Jp (2) | `'PWCi,Cio->PWCo'` | `S n N` | none |
| C sweep: core with two vectors, 3 operands | mu, nu (1); mu_tilde, nu_tilde (2); mu_dot, nu_dot (3); mu_tilde_dot, nu_tilde_dot (6) | `'PWCa,Caib,P~WCi->PWCb'` | `S a n b` in every order | (carry, core): `S n b`; (core, leaf): `S a b`; (carry, leaf) outer product: `S a n` |
| D trunk: same contraction, Tucker leg free | eta (1), eta_tilde (2), eta_dot (3), eta_tilde_dot (6), the four `_top` forms | `'PWCa,Caib,PWKCb->PWKCi'` | `S a n b` | as C |
| E TT block readout, 3 operands | H_tilde (3), H_readout (1), H_tilde_dot (9) | `'PWKCa,P~WCi,PWCb->KCaib'` | `S a n b` | any pair first: `S a n`, `S a b` or `S n b`; then one product over `W` |
| F Tucker block readout, 2 operands | V_tilde (2), V_top (1), V_tilde_dot (2) | `'PWKCi,P~Wo->KCio'` | `S n N` | none |
| G closing, seeding | `_closed`, `start_seeded` | `'PWKCa,PWCa->PWKC'` | `S r` | none |
| H not contractions | xi_gather (index), V_scatter (scatter-add), w_one_hot, r, f, w_tilde, norms, g, identity | | `S N` or less | |

Without jets the three pairwise orders of C, D, E tie at leading order; they differ in the intermediate and in the BLAS shape. With jets they do not
tie [inferred; the note at CT:1035-1046 says the same]: a product step holds the carried jet with all its slots, the core and one coefficient of the
partner. (coefficient, core) first costs `S a n b` once plus `slots x S a n`; (carried jet, core) first costs `slots x S a n b`. numpy's forced greedy
path breaks the three-way tie towards the first two operands of the string; jax passes one `jnp.einsum`.

Terms per site at order () [counted from the rules]: `f, g`: 12 of class C/D/E, 5 of A/B/F. Gauss-Newton product with the hold list: 18 and 6, each
with `K`. The `Kp` half of an exact Hessian product: 41 and 5.

No intermediate is shared between terms [read]: the pair (core, leaf), for instance, is contracted afresh in `mu`, `nu`, `mu_tilde`, `nu_tilde` and the
dot steps.

## 6. The jet group P

`P` is the leading axis block of every variable (after `d` on uniform). The only choice is SV:3034: `'scan'` on uniform, `'loop'` on ragged, passed
to every step as `form` and on to `jet_contract(over_orders=)`. Not reachable by a caller.

Inside `jet_contract` (CT:864-1106): `m = 0` is one `contract`. One jet operand: one contraction ("ride"). A product keeps `P` on the operand with
most slots and takes each other one coefficient at a time. `'scan'` acts only for `m = 1` and a partner as large as the box (`first_full`, CT:731):
`lax.scan` over its coefficients, the carried jet shifted by one slot per step (a `concatenate`). A leaf partner (2 slots for a line) and every
`m >= 2` case are Python loops under both forms. The `_top` steps loop in Python over the leaf's slots and `stack` (ST:246, 565, 691, 719).

Cost of the two forms for full x full at order n [ran, `s06`]: `'loop'` contracts `(n+1)(n+2)/2` carrier slots, `'scan'` `(n+1)²` (constant shapes,
zeros included): about twice the flops for a program that does not grow with n. In `f, g` at order (2,) on uniform, 4 terms per site use the
nested scan [scan count ran]: eta, one term each of mu_tilde and nu_tilde, one H readout [which ones: inferred from `_jet_roles`].

## 7. Held variables

`HeldVariables` (SV:1114-1245): frozen dataclass, 43 slots, one per public computed variable; a jax pytree whose leaves are the filled slots and whose
static structure is their names. Only `sampling_variables(held=)` and `fit_variables(held=)` (FIT:426) accept one; only `fit_variables` returns one.
The typed wrappers (`tv_probe_transpose`, the corewise transposes and Hessians, uniform twins) build one internally only to pass `c` as
`JtJp_seed` or `w_tilde`, so each wrapper call recomputes xi, mu, nu, eta.

`fit_variables` holds `_HOLD_LIST = ('xi', 'mu', 'nu', 'eta', 'r')` (FIT:98), and only those the call computes anyway (`computed_names` first, then
the call). Per engine call a held variable is shape-checked, cast, and on uniform masked again (a copy).

Recomputed because not held [ran, `s01`]: an exact Hessian product recomputes five direction-independent rows each time: `w_tilde`, `xi_tilde`,
`mu_tilde`, `nu_L`, `nu_L_tilde` (one whole step, one map, three sweeps). `LocalModel.gradient` after the build recomputes the whole tilde path. `gn_quadratic`
(`Jp_norm_sq`) and `hvp` (`JtJp`) are separate calls and each runs the dot path (FIT:755, 773).

A held variable is valid only for the same frame, batch and boundary data; the record carries no identity (the caller's precondition).

## 8. Easy to miss

| Item | Where | Note |
|---|---|---|
| Uniform does not vectorize over sites | CM:305-332 | `lax.scan` for maps too. CLAUDE.md says the uniform layout exists "so that jax can vectorize over modes"; the code gains one body per rule, not vectorization |
| Uniform pads every site to the largest size | SV:1362-1365 | end sites with bond 1 cost `r_max`; every mode costs `N_max` |
| Re-masking every call on uniform | SV:3006-3013, 3052 | a fresh copy of `w`, `y`, full weight, stores, directions, held variables in, and every output out |
| Chain copies | SV:1931-1934, CM:416-459 | slices of all scan inputs, stacked output, concatenation with the start; right sweeps reverse twice |
| Start values materialized | ST:1263-1294 | a full `F + W + [K] + C + (r,)` array per sweep |
| Mixed numpy and jax inputs | SV:2981, 3018 | any jax input makes the call jax; a numpy sample is then transferred host to device on every call |
| `y` shared across a stack | SV:1808-1827 | `broadcast_to` the full `C` every call (a view on numpy) |
| Result dtype | SV:3014-3017 | lowest float precision among inputs read; no dtype argument |
| Scatter | ST:844-849 | `np.add.at` on numpy |
| numpy entries index on uniform | SV:2060-2079 | range check and `np.where` on the host every call |
| No Python loop over K or C | ST | both are einsum batch groups |
| End steps | SV:1926 | sweeps run d-1 steps; the outgoing end is its own row, run only when read. Nothing wasted there |
| Sharding | - | no device or sharding code in the engine; the strings never reshape (CT:598-599) |

Docstring against code: `Rule.start`'s comment (SV:476-478) says `'zeros'`; the code uses `(b,)` or `(node, b)` and a `None` argument for zero. The
import-time check's message names `_ZEROS` (SV:884), which is not defined: a malformed row would raise `NameError`. Dormant.

## Not checked

- The contraction order `jnp.einsum` actually picks, and any XLA fusion or buffer reuse under jit (slices, `where`, concatenations may be elided).
- GPU behaviour of anything; all runs were CPU, toy sizes.
- Peak memory by measurement; section 3 is from shapes and code.
- Flop counts in section 5 are derived by hand from the strings, not profiled.
- Sharding: `tests/test_contractions_sharding.py` was not run or read.
- The frontend's safe-mode checks on the path to the engine, and the optimizers' own jit structure (another scout).
- `jets.py` and `contractions.py` beyond the functions cited; `data_preparation.py`; `packing.py` beyond `_notes` and the rule core.
- The apply and entries kinds under jit; `BoundaryMessage` inputs; `m >= 2` beyond the jaxpr count.
- Whether a ragged whole-call jit at large d compiles in acceptable time (only jaxpr sizes were counted).
