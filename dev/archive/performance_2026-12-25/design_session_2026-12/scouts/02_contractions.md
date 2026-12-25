# Scout 02: the two contraction interpreters as they are today

Branch `graded-messages` at `8417861b2`. `C.py` = `t3toolbox/backend/base/contractions.py`. Read from code; every
"ran" is one of `scout/scripts/s02_{census,paths,carrier,hook,jaxpr,numpy_kernels,overhead_counts,eager_compiles}.py`
(shapes and counts only, no timings; `s02_modes.py` there is another scout's). Envs: jax 0.10.2 / numpy 2.4.6
(`t3toolbox`), jax 0.4.30 / numpy 1.22.4 (`tttt`); opt_einsum 3.4.0 in both (`paths.py` identical). Inferences are
marked *(inference)*.

## 1. `contract`: from string to result

| Stage | Where | Cached on | Notes |
|---|---|---|---|
| keyword check | `C.py:525-530` | no | only `len_<G>` is accepted; any other keyword is a `TypeError`. No `optimize`/path argument exists |
| size check | `_checked_subscripts`, `C.py:402-415` | lru 4096: (raw string, operand shapes, sorted `len_*`) | a warm call is this one lookup |
| parse, solve, expand | `_expanded_subscripts`, `C.py:347-399` (parser 149-194, exact `Fraction` solver 230-344) | lru unbounded: (raw string, ndims, `len_*`) | reached only on a miss of the stage above; the solver is not rerun for shapes seen before (ran: hits 0, misses 2 after six calls) |
| backend | `C.py:533-534` | no | `tree_contains_jax(operands)` |
| einsum | `C.py:535-539` | path: lru unbounded on the grouped string | jax, or 2 operands or fewer: `xnp.einsum(expanded, *ops)`, no `optimize`. numpy with 3 or more: `np.einsum(..., optimize=['einsum_path', ...])` from `_pairwise_path` |

`_grouped_einsum` (`C.py:110-122`) has no caller; `contract` repeats its dispatch inline, and the comment at `C.py:71`
says otherwise (unit item 3, confirmed by grep).

**numpy path, `_pairwise_path` (`C.py:89-107`).** Greedy on the *grouped* string: repeatedly pair the two terms whose
character sets share the most symbols; a group is one symbol whatever its axis count; the merged term goes last.
Ties: Python's `max` keeps the first maximum of the enumeration (0,1), (0,2), (1,2). It exists because numpy's own
optimizer runs a flop-tied multi-operand contraction as one `c_einsum` (comment, `C.py:71-86`). It never sees a size.
Two consequences (ran, `s02_paths.py`, `s02_numpy_kernels.py`):

- A group of zero axes and a kept batch group both count as shared symbols. At order `()` the engine's mu literal
  `'PWCa,Caib,P~WCi->PWCb'` gets (0,2) first, a batched outer product of `mu` and `xi` (P, W, C shared: 3 against 2),
  while the same contraction written `'WCa,Caib,WCi->WCb'` gets (0,1). The docstring's "so no outer products" does not hold.
- What a pair reaches depends on the numpy version:

| | numpy 2.4.6 | numpy 1.22.4 |
|---|---|---|
| a 2-operand `contract` | one bare `c_einsum` (no `optimize`) | the same |
| each pair of a 3-operand call | `bmm_einsum` -> `matmul`, with `c_einsum` transposes | `tensordot` only where `_can_dot` allows; among its conditions, no axis both shared and kept. With `W` or `C` on both, `c_einsum` |

So "every step BLAS" (`C.py:79`, `C.py:118`) holds only for 3-operand calls on numpy 2.x. 85 of the library's 94 distinct
`contract` strings and 16 of the engine's 47 `jet_contract` literals are 2-operand.

**jax path.** `optimize` is not passed. `jnp.einsum`'s default is `'auto'` in 0.10.2 (`jax/_src/numpy/einsum.py:47`)
and `'optimal'` in 0.4.30 (`lax_numpy.py:4929`). Both call
`opt_einsum.contract_path(*operands, einsum_call=True, use_blas=True, optimize=...)` in Python (`einsum.py:309`;
`lax_numpy.py:5181`), with the static shapes, with no `memory_limit`. `'auto'` is `optimal` up to 4 operands
(`opt_einsum/paths.py:1320-1340`), so for every library string (3 operands at most) the two versions choose alike.
`optimal` (`paths.py:201-282`) is an exhaustive search over pair sequences minimizing the summed `flop_count`
(`helpers.py:106-144`): the product of the sizes of every index in the pair, times 2 if an index is summed. Strict
improvement only, so the first enumerated order wins a tie. The result is executed by `_einsum` as one
`lax.dot_general` per pair (`einsum.py:503-579`; shared kept axes become batch dimensions), a `transpose` where the
axis order differs (590-592), a `squeeze` for a size-1 axis (479-484: the `~` case). Three operands at once raise
(580-584). An explicit path is honoured: `jnp.einsum(..., optimize=[(1,2),(0,1)])` (ran, `s02_hook.py`).

**So "jit-compiled jax picks good orders" means:** opt_einsum's flop-count search, run in Python at trace time (and
on every eager call), size-aware, blind to memory and to which kernel a pair becomes. Not XLA, not jit. XLA after
optimization (ran on CPU, one string, `s02_jaxpr.py` (d)) kept the pairing: the contraction-free `dot_general` (the
batched outer product) became a fused broadcast-multiply, the other one `dot` with XLA's own transposes and bitcasts.
GPU lowering not checked.

**Eager overhead per warm call** (function-call counts, `s02_overhead_counts.py`): numpy 3 operands 181 Python calls
(5 in `contractions.py`, the rest numpy's `einsum_path` front end, re-parsed every call); numpy 2 operands 53; jax eager
710 (opt_einsum's search rerun every call, then a cached jitted `_einsum`); inside a jitted caller, none. Eager jax
compiles `_einsum` once per (string, operand shapes): one trace and one backend compile for each new `W`
(`s02_eager_compiles.py`).

## 2. `jet_contract` (`C.py:864-1106`)

Jets: an operand whose term has `P` carries `m = lens.P` leading jet axes with sizes of its own; `order` is the
output's jet shape, box `F = order + 1`. Roles are static (`_jet_roles`, `C.py:710-747`, lru on (string, jet sizes,
order)): jet operands ranked by slots after clipping to the box, **ties to the first in the string**.

| Kind | Condition | What runs | `contract` calls |
|---|---|---|---|
| no jets | `m = 0` | the literal as written (`C.py:1006`) | 1 |
| ride | 1 jet operand, `P` out | slice to box, contract, zero-pad (1019-1023) | 1 |
| product | 2 or more, `P` out | the **carrier** (most slots) keeps `P`; every other jet operand is taken one multi-index at a time: carrier sliced to `box - offset`, contract, pad into the box at the offset, add (1047-1064) | one per combination of partners' multi-indices inside the box |
| readout | no `P` out | the **pair** (two with most slots) is folded along the jet axes in one contraction, the second flipped (`sum_k a[k] b[c-k]`); the rest taken one multi-index at a time (1075-1099) | one per such combination; exactly 1 for two jets |
| lone readout / unreachable corner | | one slice; or zeros by one contraction (1067-1073, 1100-1105) | 1 |

One jet variable, order `p` (ran: `s02_jaxpr.py`, `s02_numpy_kernels.py`; the suite pins the counts,
`tests/test_jet_contract.py:608-652`):

| Case | `'loop'` | `'scan'` |
|---|---|---|
| two full jets | `p+1` calls, carrier slots `p+1, p, ..., 1`: `(p+1)(p+2)/2` slot-contractions | 1 call + a scan of `p` steps, every step on all `p+1` slots (zeros shifted in): `(p+1)^2` slot-contractions, about twice the arithmetic |
| full jet and a 2-slot leaf (an affine input) | 2 calls | 2 calls: a partner smaller than the box is looped under both. At `p = 1` the leaf is full, so it is scanned |
| three full jets, product | `(p+1)(p+2)/2` calls | the first full partner scanned, the other looped: `p+1` scans |
| readout, three full jets | `p+1` calls | 1 call + scan of `p` |
| `k` full-jet operands, product | `C(p+k-1, k-1)` calls | `C(p+k-2, k-2)` scans |

- **The scan** (`_jet_scan` 840-861, body `_jet_scan_step` 820-835, memoized on (step string, `lens`, carrier
  position, partner position), 805-811). Carry: `(total, carried jet, the other operands)`; scanned input: one
  coefficient of the partner. Body: shift the carried jet one slot up (`_shifted_up`, a `concatenate` with zeros),
  one `contract`, add. On numpy the scan is a Python loop, the same `p+1` calls.
- **Memory.** Nothing is in place. Loop: the operands, the running `product` (box-sized), each `part` and its padded
  copy (box-sized), and `contract`'s pair intermediate. Scan: the carry holds `total` and a fresh shifted copy of the
  carrier per step.
- **Affine operands** have no special path: a 2-slot leaf is an operand with jet size 2.
- **Several jet variables** (`m >= 2`): `scannable` is `None`, both forms loop over `itertools.product` of the
  partners' multi-indices in the box (`C.py:1028-1032`); two full jets at order `(p, p)`: `(p+1)^2` calls (ran: 4, 9,
  16). Structurally zero slots (slot `(1,1)` of an affine jet) are looped like any other.

**Markers.**

| Marker | Lines | Says |
|---|---|---|
| `PART 2 (row 5.4)` | `C.py:589-592`, `1028-1029` | with `m >= 2` both forms loop, the compiled program grows with the box; a scan over several jet axes, the order of the multi-indices and transforms are Part 2's, behind this signature |
| `PART 2 (row 5.5)` | `C.py:594-595`, `1035-1046` | the order inside a step is `contract`'s default, deliberately not fixed; the xfail is the reminder |
| the xfail | `tests/test_jet_contract.py:1040-1063` (`TestOrderInsideAStep`, 894) | on numpy no product step should pair the carried jet with a no-jet operand first |

(The unit page cites 587, 1028 and 1038; today 589/594, 1028/1035 and 1040.)

**The "carried jet with the core first" problem.** A product step is `'PWCa,Caib,~WCi->PWCb'`: carrier
`(p+1, W, C, ra)`, core `(C, ra, n, rb)`, one coefficient `(W, C, n)`. Every pair shares two symbols, so numpy takes
(0,1): carrier with core, an intermediate `(p+1)·W·n·rb` and `(p+1)·W·ra·n·rb` multiplies, at every step. Core with
coefficient first costs `W·ra·n·rb` once (no `P`), intermediate `W·ra·rb`, then `(p+1)·W·ra·rb`: a ratio of about
`(p+1)·n / (n + p + 1)`. Of the 19 distinct 3-operand product step strings my enumeration of the engine's literals
gave (`s02_hook.py`), numpy pairs the carrier with the core first in 16; jax pairs the coefficient with the core on
full-slot steps at the test's sizes (982-990).

**Smallest fix:** the product branch names the first pair itself, which needs `contract` to take a path (a keyword
beside `len_*`, forwarded to `optimize=` on both backends), or two explicit `contract` calls with a derived
intermediate term. Two cautions from section 6: the rule "coefficient with core first" is not the cheapest in every
regime, and the carrier choice costs more than the pair choice where `K` sits on the partner.

## 3. Specifying an order today; what a hook touches

Nothing accepts one: `contract` refuses unknown keywords; `jet_contract` takes `lens`, `order`, `over_orders` only;
the only `optimize=` outside `C.py` is the dense reference (`reference/sampling_definitions.py:605`).

`over_orders` is not a user setting either: `form = 'scan' if uniform else 'loop'`
(`sampling_variables.py:3034`).

A static passed like `form` would touch: `contract` (525-539); `jet_contract`'s signature and its `contract` calls
(1007, 1022, 1057, 1073, 1092, 1105; 835, 855); the key of `_jet_scan_body` (805); the 94 call sites of
`sampling_steps.py`; `_site_body` / `_sweep_body` keys and `_run` (`sampling_variables.py:1856-1926`); line 3034.
A per-string table would be keyed by the **derived step string**, not the literal: one literal yields different step
strings as the roles change with the jet sizes.

Census (AST scan, `s02_census.py`):

| | calls | literal | distinct | by operand count |
|---|---|---|---|---|
| `jet_contract` in `sampling_steps.py` (the only caller) | 94 | 94 | 47 (35 ignoring `~`) | 2: 16, 3: 31 |
| `contract` elsewhere in the library | 131 | 131 | 94 | 2: 85, 3: 9 |
| `contract` inside `jet_contract` | 8 | 0 (derived) | | |

No `contract(` call in `backend/sampling/`. Maximum operand count: 3, everywhere. The engine's literals by kind
(ignoring `~`): 7 rides, 13 products (10 with a core), 15 readouts (3 with a core, 6 of three jets). They produce
about 40 distinct 3-operand step strings (orders 1 and 4, full or line leaves).

**"3 operands, so the order is which pair first": correct, with three additions.** (a) On numpy the pair's kernel
differs by version (section 1), on jax by whether the pair is contraction-free. (b) Inside `jet_contract` there are
two further choices of the same nature: which jet is the carrier, and loop or scan. (c) The best pair depends on sizes
(section 6), so one pair per string is not one answer per problem.

## 4. `jets.py` (1828 lines)

Data-side only: the data metric, the flip of the jet axes, dual-jet converters, derivative-to-Taylor conversion,
`affine_jet`, `index_to_one_hot`. No contraction. Relevant to cost:

- A jet is a dense array with `m` **leading** jet axes (after the mode axis `(d,)` when packed): the full box,
  row-major, no total-degree truncation, structurally zero slots stored. `affine_jet` (1651-1741) stores explicit
  zeros for the mixed slots, sizes `(2,)*m`.
- Engine side: an end bond's boundary vector is a constant polynomial on the full box (`sampling_steps.py:37-38`),
  so its higher slots are stored zeros that every later step contracts.

## 5. Under jax tracing (ran, `s02_jaxpr.py`)

| Call | Primitives in the jaxpr |
|---|---|
| `contract`, 2 operands | 1 `dot_general`, 0 or 1 `transpose` |
| `contract`, 3 operands | 2 `dot_general`, 0 to 2 `transpose`, a `squeeze` for a size-1 `~` axis |
| groups of 2 axes each | the same: every sub-axis is its own batch dimension; **no `reshape`** at the jax level |

Two full jets, `'PWCa,Caib,PWCb->PWCi'`:

| `p` | `'loop'`: equations (`dot_general`) | `'scan'`: top + body |
|---|---|---|
| 1 | 15 (4) | 7 + 8 |
| 4 | 45 (10) | 7 + 8 |
| 16 | 165 (34) | 7 + 8 |

Under `'loop'` the program grows **linearly** in `p` (`5 + 10p` equations, `2(p+1)` `dot_general`), not as `p^2/2`:
each call handles all remaining slots of the carrier at once, with a different shape each time. Under `'scan'` it is
constant. With `m = 2` both grow with the box volume (order `(3,3)`: 155 equations, 32 `dot_general`).

Traces and backend compiles (`jax.monitoring`), `p = 4`: a jitted wrapper, either form: 1 and 1, then none. Eager
jax: `'loop'` 11 traces and 16 backend compiles on the first call (*inference:* one per distinct shape of each
einsum, slice, pad and add; counted in a process where some were already compiled); `'scan'` 2 and 2.

## 6. Which pair first: `s02_paths.py`, `s02_carrier.py`

`W = 1e5`, order 4 (`P = 5` slots). Flops in opt_einsum's convention; the second number is the largest intermediate.
jax = `'auto'` = `'optimal'`.

| Step string | Sizes | numpy today | jax | (0,1) first | (0,2) first | (1,2) first |
|---|---|---|---|---|---|---|
| `'PWCa,Caib,P~WCi->PWCb'`, no jets | r=50, n=20 | (0,2) | (0,2) | 1.020e10, 1.0e8 | 1.010e10, 1.0e8 | 1.050e10, 2.5e8 |
| the same | r=10, n=40 | (0,2) | (1,2) | 8.8e8, 4e7 | 8.4e8, 4e7 | 8.2e8, 1e7 |
| `'PWCa,Caib,~WCi->PWCb'`, carrier 5 slots | r=50, n=20 | (0,1) | (1,2) | 5.10e10, 5e8 | 5.05e10, 5e8 | 1.25e10, 2.5e8 |
| the same, carrier 1 slot (a late loop step) | r=50, n=20 | (0,1) | (0,2) | 1.020e10 | 1.010e10 | 1.050e10 |
| `'PWCa,Caib,WKCb->PWKCi'` (eta) | K=(), C=() | (0,1) | (1,2) | 5.10e10, 5e8 | 5.13e10, 1.25e9 | 1.10e10, 1e8 |
| the same | K=(8,), C=(3,) | (0,1) | **(0,1)** | 1.74e11, 1.5e9 | 1.23e12, 3e10 | 2.64e11, 2.4e9 |
| `'Caib,PWCi,WKCb->PWKCa'` (nu, full leaf) | K=(), C=() | (0,1) | (0,2) | 5.25e10, 1.25e9 | 1.10e10, 1e8 | 5.05e10, 5e8 |
| `'PWCa,~WCi,PWKCb->KCaib'` (H readout) | K=(), C=() | (0,2) | (0,2) | 5.05e10, 5e8 | 1.25e10, 2.5e8 | 5.05e10, 5e8 |
| `'PWCa,Caib,PWKCb->WKCi'` (eta_top) | K=(8,), C=(3,) | (0,2) | (0,1) | 1.74e11, 1.5e9 | 3.00e11, 6e9 | 1.22e12, 1.2e10 |

Findings:

1. **With no jets the three orders tie in the leading term** (`W·ra·n·rb`): they differ by 1 to 4 percent in flops,
   and opt_einsum's choice flips with `n` against `r`. They differ by 2.5 to 4 times in intermediate size, and in
   kind: outer product then one large contraction, against a contraction then a batched small one. A flop count
   cannot rank them. *(Which is faster is not something this scout measured.)*
2. **With jets the orders differ by 4 to 5 times** at order 4, and opt_einsum picks the cheap one where the carrier
   has all its slots.
3. **"Coefficient with core first" is not universal.** With `K = 8` on the partner and 5 slots on the carrier, the
   flop-optimal first pair is the carried jet with the core. The xfail asserts the opposite rule at `K = 2`.
4. **The carrier choice is a cost choice.** For `'PWCa,Caib,PWKCb->PWKCi'` the tie goes to `mu` (no `K`); carrying
   the `K` operand instead lets the core meet an operand with neither `P` nor `K`: 1.8e10 against 5.8e10 flops at
   `K = 8`, 1.2e10 against 2.2e10 at `K = 2`, equal at `K = 1` (each with its best pair). Twin strings that differ
   only in which side has `K` get different costs from the tie-break.

## Not checked

- Any timing, any GPU, any large run; whether flop counts track time on any hardware.
- XLA's lowering of a batched `dot_general` on GPU (cuBLAS or other kernels); XLA's passes were read from one
  compiled CPU program, not from XLA's source.
- Whether XLA hoists the pass-through operands of the scan carry, or fuses the pad and add of `'loop'`; peak memory
  of either form under jit (the memory notes in section 2 are read from the Python, eager semantics).
- jax 0.4.30 was read from source only (default `optimize`, pairwise `dot_general`); nothing was traced in that env.
  The numpy 1.22 kernel table was run there.
- The engine's uniform layout (`xmap`/`xscan` over sites) around these calls, and sharding: other scouts.
- The 9 three-operand `contract` strings outside the engine (`t3_linalg.py`, `tt_operations.py`): counted, not
  analysed.
- The history and timings quoted in `dev/units/performance_options/carried_over.md` items 12 and 18: read, not
  re-derived.
