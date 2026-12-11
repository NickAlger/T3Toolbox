# E. Replay of the 56 mistakes against shape contracts

Written 2026-12-03. Method: every plausible mistake of `experiments/exp_mistakes.py` and `exp_followups.py` (the
experiments' own inputs, same seeds) is passed to `shapespec.match_shapes` with the contracts the function's signature
declares (`prototype/contracts.py`, each with the file:line it was read from). The library function is not called.
Script: `prototype/replay_mistakes.py` (output `replay_mistakes.out.txt`, rows `replay_rows.json`); the extra probes behind
the false-positive and bug sections: `prototype/replay_extras.py` (output `replay_extras.out.txt`). 75 calls: 56 mistakes,
18 controls (correct inputs), 1 extra (#45). "Today" is B's classification (section 5), "weak error" = B's "stack_shape mismatch" family
(early, but names neither function nor argument).

## Tallies

**Controls: 18 of 18 correct inputs pass** (stacked and unstacked, ragged and uniform, K and no K, packed and ragged ww,
garbage padding under correct masks). The only correct inputs the contract refuses are the permissive paths under
"False positives" below, and none is a control in the sense of a documented input.

**56 mistakes: 50 caught, 6 not caught. Every one of the 50 messages names the offending argument; 32 also match the specific element I expected**
(`ww[1]`, `x.tt_cores[1]`, `variations.V[1]`); for the other 18 no element applies (length or container errors) or the message names the array of the first core (`y.tucker_cores[0]`) without a hand-set expectation.

| today | n | caught by the contract | not caught |
|---|---|---|---|
| silent, numerically WRONG | 5 | **4** (t3_apply short tt_cores; t3_add d=3+2; t3_inner_product d=3 vs 2; t3_to_dense short tucker_cores) | 1 (garbage padding + all-True masks) |
| silent, right (permissive path) | 7 | 5 *refused* (a behaviour change, see false positives) | 2 (W/C order; C+W read as W) |
| opaque or deep error (IndexError, unpack, numpy einsum/concat/reshape) | 23 | **21 replaced by a message naming the argument** (and, for 18, the element and the value it disagrees with) | 2 (index value out of range, fv_to_t3 index 7) |
| weak error (`stack_shape mismatch: (1,) vs (3,)`) | 6 | 6, now naming `y.tucker_cores[0]` and where `C` was first read | 0 |
| good error already | 15 | 14 (same information, different words) | 1 (`t3_concatenate` seam rank) |

Message quality, typical: today `IndexError: tuple index out of range` becomes
`t3_probe: ww has len = 2, but d = 3 (from x.tucker_cores)`; today numpy's `Size of label 'a' for operand 1 (2) does not match
previous terms (5)` becomes `t3_probe: x.tt_cores[1], of shape (5, 3, 2), has axis 0 = 5, but r[1] = 2 (from x.tt_cores[0], shape (1, 2, 2))`.
Swapped frame/variations or swapped (tucker, tt) cores are caught at the container or the axis count, but the message never says "swapped".

## What the contract cannot catch (6)

| # | mistake | why |
|---|---|---|
| 8 | `t3_probe`: C+W given where W is meant (C=(2,), ww with (2,3)) | NOMINAL: W is a free group; (2,3) is a valid W. Only the user's intent says the 2 was C. |
| 9 | C=(3,), W=(3,): the two groups in the wrong order | NOMINAL: equal sizes, no shape distinguishes them. |
| 17 | `t3_entries` index value 9 for a mode of size 4 | VALUE-DEPENDENT: contracts constrain shapes, not values (numpy raises today; jax clips). A `int<N_i` value tag would need a data read (not jit-safe). |
| 50 | `fv_to_t3` index `(True, 7)`, d = 3 | VALUE-DEPENDENT, same: the contract checks `is_tt` bool and `i` int; the bound `i < d` is a value relation. |
| 61 | `t3_concatenate`: x0's last TT rank 1 vs x1's first 2 | Cross-argument TAIL relation (`r_d` of one sequence against `r_0` of another): a family is indexed by its own position only. The contract also had to give each argument its own `d` (`da`, `db`), so the seam is simply absent. Needs a way to bind `r_0` and `r_d` as names. |
| 73 | `ut3_apply`: garbage padding with all-True masks | VALUE-DEPENDENT: the masks are well-shaped host bools; that they claim the padding is real is content. Also not expressible: `N >= max(shape)` (relation of a size to the values of a static tuple; `shape` can only be given as `given={'N_i': shape}`), and "masks are a deterministic prefix per rank". |

## False positives: correct inputs the contract refuses

None of the 18 controls is refused. But five mistakes that are **accepted today** (silent-right) are refused, and one extra probe:

1. **`tv_to_dense` / `tv_retract` with variations that broadcast over the frame's stack** (#41 variations unstacked over a frame with C=(3,); #42 C=(1,)). Numerically right (B's `exp_followups`), and deliberate (`t3_conversions.py:35`: "Cores may carry different (but broadcastable) leading stack axes (e.g. a tangent term mixes a ..."). The strict `K+C` contract of `tv_probe` (the engine refuses these there, correctly) is wrong for these two functions.
   What the contract would have to say: the variations' stack is *numpy-broadcastable to C*. `contracts.VARIATIONS_BCAST` (`len=d, elm_shape=C+(nU_i,N_i), broadcast`) does this: #43 and #44 pass, a wrong C=(2,) over C=(3,) and variations of another base point are still caught (`variations.V[1], of shape (2, 5), does not broadcast to (3, 5)`), the swap is still caught. **But** the `broadcast` tag cannot carry a tangent stack `K` (probe: `tv_probe` with K=(4,) is refused: `does not broadcast to (2, 4)`), so if `tv_to_dense` also accepts K+C it needs the missing mark: `K+~~C` (a group that may have fewer axes), not available. The size-1 mark `~C` allows size 1 but not absent axes.
2. **Float or jax-array masks** (#70, #71): accepted eagerly, enforced only under jit. The contract (`HOST bool`) refuses them eagerly. This is the documented contract (CLAUDE.md: masks are always host numpy), so refusing is arguably the fix, but it is a behaviour change (jax masks work in eager mode today, float32).
3. **A ragged point passed to `ut3_apply`** (#74): the layer is inferred, the result right. The contract `UT3` refuses it (`x must be a tuple (tucker_supercore, tt_supercore, shape, masks); got a tuple of 2`). Accepting both needs a contract-level alternative (`A | B`); the grammar has `| None` only (alternatives exist at the comment level, as labels). The mirror case (uniform point to `t3_apply`) is already refused by the library and by the contract.
4. **Entries index members as nested lists** (`replay_extras`): the signature says "a member is an array, an integer or a (nested) list"; the contract refuses a list (`index[0] must be one array; got a list of 2`). Python ints pass (W=()). The contract must be applied to the packed/normalised index, as the library's own `packing` does, not to the raw argument.
5. **ww in two forms**: ragged `F_in_i+W+(N_i,)` or packed `(d,)+F_in+W+(N,)` are two contracts; the caller picks by form (done in `replay_mistakes.ut3apply`). Same alternative-gap as 3.

## Prototype bugs, awkward messages, and gaps (each with a reproduction)

Run all of these as `match_shapes` calls from `prototype/` (`contracts.py` and `shapespec.py` importable). No crash or wrong
answer was found in the prototype; what follows is message quality and missing grammar.

1. **Awkward length message with an offset.** `match_shapes('f', weights=(w, WEIGHTS))` with `tt_weights` of length 3 (d) says
   `weights.tt_weights has len-1 = 2, but d = 3 (from x0.tucker_cores)`; it should say "has 3 arrays; expected d+1 = 4".
   (`replay_extras.out.txt`, "len=d+1 too short"; row #58.)
2. **Self-referential provenance.** `UT3` with tt_supercore shape `(3,2,2,5)` (the two `r` axes disagree): `x.tt_supercore, of shape (3, 2, 2, 5), has axis 3 = 5, but r = 2 (from x.tt_supercore, shape (3, 2, 2, 5))`: the "from" is the same array. It should say "axes 1 and 3 of one array must be equal (the uniform r)".
3. **Stack-count errors are cryptic.** t3_add x unstacked + y C=(3,) (#23), tv_to_dense frame C=(3,) with unstacked variations (#41), tv_probe (#55): `y.tucker_cores[0] has shape (3, 2, 4), 3 axes: the wrong number for its contract, where C has 0 (from the arguments before it)`. Correct, but it should say the argument has one extra leading axis (a stack) that `x` lacks. The same text appears for a swapped T3 with C=(2,) (`x.tt_cores[0] has shape (2, 2, 4), 3 axes ...`): a swapped pair is not named as such.
4. **"too few axes" for a swapped T3** (#3, #26): `x.tt_cores[0] has shape (2, 4): too few axes`. Correct; adding "this looks like a tucker core" is a hint the contract could carry (a `swap_hint` field).
5. **Two near-identical contracts per second T3.** `t3_add` needs `T3_Y` with renamed rank families (`ny_i`, `ry_i`): the grammar has no "this contract again with ranks free" form, so each binary function writes `t3_contract('y')`. `t3_concatenate` needs per-argument `d` (`da`, `db`).
6. **No alternatives, no sequence-of-Structs.** `t3_concatenate(xx)` takes a list of T3s of differing d: not expressible (the replay uses two arguments); ragged-or-packed ww and ragged-or-uniform point are two contracts chosen by the caller (false positives 3 and 5).
7. **`broadcast` cannot carry a `K` group; `~C` does not allow absent axes** (false positive 1). Repro: `match_shapes('tv_probe', frame=(frame, FRAME), variations=(K4(var), VARIATIONS_BCAST), ww=(w, WW), given={'len_F_in': 0})` -> `variations.V[0], of shape (4, 2, 4), does not broadcast to (2, 4)`.
8. **Static values cannot bind variables.** The uniform point's `shape` tuple holds the `N_i` as *values*; the contract can only check its length (`len=d, elm_shape=(), int`). The replay passes `given={'N_i': x[2]}` by hand (host-side glue). Likewise `N >= max(N_i)`.
9. **No value relations** (false negatives 17, 50): an `int<d`-style tag or a separate runtime check is needed.
10. **No tail binding** (false negative 61), and no way to say a TT's end ranks are 1 (`r_0 = r_d = 1` for a squashed T3; the contract allows any).
11. **Value-checking is out of scope by design** (73): masks well-shaped but wrong in content, garbage under permissive masks.

## Files

- `/home/nick/repos/T3Toolbox/dev/validator/prototype/contracts.py`
- `/home/nick/repos/T3Toolbox/dev/validator/prototype/replay_mistakes.py` (+ `.out.txt`, `replay_rows.json`)
- `/home/nick/repos/T3Toolbox/dev/validator/prototype/replay_extras.py` (+ `.out.txt`)

## The table

| # | function | mistake | today | today: message | with the contract |
|---|---|---|---|---|---|
| 1 | `t3_probe` | correct call | control |  | control: passes |
| 2 | `t3_probe` | ww has d-1 = 2 vectors | opaque/deep error | IndexError: tuple index out of range (depth 6) | **caught** (ValueError, arg named, element n/a): t3_probe: ww has len = 2, but d = 3 (from x.tucker_cores) |
| 3 | `t3_probe` | x = (tt_cores, tucker_cores) swapped | opaque/deep error | IndexError: tuple index out of range (depth 6) | **caught** (ValueError, arg named, element named): t3_probe: x.tt_cores[0] has shape (2, 4): too few axes |
| 4 | `t3_probe` | tt_cores[1] leading rank 5, should be 2 | opaque/deep error | ValueError: Size of label 'a' for operand 1 (2) does not match previous terms (5) (depth 11, numpy) | **caught** (ValueError, arg named, element named): t3_probe: x.tt_cores[1], of shape (5, 3, 2), has axis 0 = 5, but r[1] = 2 (from x.tt_cores[0], shape (1, 2, 2)) |
| 5 | `t3_probe` | ww[1] has width 7, mode size 5 | good error | ValueError: sampling_variables: every input must have its mode size N_i, read off D[1]: w[1] has shape (3, ... | **caught** (ValueError, arg named, element named): t3_probe: ww[1], of shape (3, 7), has axis 1 = 7, but N[1] = 5 (from x.tucker_cores[1], shape (3, 5)) |
| 6 | `t3_probe` | ww[1] has W=(4,), others W=(3,) | good error | ValueError: ... must have the sample stack W, read off w[0]: w[1] has shape (4, 5), where W = (3,) ... | **caught** (ValueError, arg named, element named): t3_probe: ww[1], of shape (4, 5), has the axes W = (4,), but W = (3,) (from ww[0], shape (3, 4)) |
| 7 | `t3_probe` | ww[1] has W=(1,), others W=(3,) (size 1: would broadcast) | good error | ValueError: same message (engine requires equal W) | **caught** (ValueError, arg named, element named): t3_probe: ww[1], of shape (1, 5), has the axes W = (1,), but W = (3,) (from ww[0], shape (3, 4)) |
| 8 | `t3_probe` | C=(2,); ww given as C+W = (2,3) instead of W = (3,) | silent, right | silent: read as W=(2,3); output (2,3,2,N) | **not caught** |
| 9 | `t3_probe` | C=(3,), W=(3,): W/C order (equal sizes) | silent, right | silent: output (3,3,N), indistinguishable | **not caught** |
| 10 | `t3_probe` | correct stacked call C=(3,), W=(3,) | control |  | control: passes |
| 11 | `t3_apply` | correct call | control |  | control: passes |
| 12 | `t3_apply` | ww[1] has width 7, mode size 5 | good error | ValueError: ... mode size N_i, read off D[1]: w[1] has shape (3, 7), where N_1 = 5 | **caught** (ValueError, arg named, element named): t3_apply: ww[1], of shape (3, 7), has axis 1 = 7, but N[1] = 5 (from x.tucker_cores[1], shape (3, 5)) |
| 13 | `t3_apply` | ww has 4 vectors for d=3 | opaque/deep error | IndexError: tuple index out of range (depth 4) | **caught** (ValueError, arg named, element n/a): t3_apply: ww has len = 4, but d = 3 (from x.tucker_cores) |
| 14 | `t3_apply` | tt_cores has 2 cores, tucker_cores 3 | silent, WRONG | silent, WRONG: z differs from the correct value by 1.0e2 | **caught** (ValueError, arg named, element named): t3_apply: x.tt_cores has len = 2, but d = 3 (from x.tucker_cores) |
| 15 | `t3_entries` | correct call | control |  | control: passes |
| 16 | `t3_entries` | index has 2 members, d=3 | good error | ValueError: sampling_variables: the entries index has one member per mode, d = 3; got 2 | **caught** (ValueError, arg named, element n/a): t3_entries: index has len = 2, but d = 3 (from x.tucker_cores) |
| 17 | `t3_entries` | index value 9, mode size 4 | opaque/deep error | IndexError: index 9 is out of bounds for axis 1 with size 4 (numpy; jax would clip) | **not caught** |
| 18 | `t3_entries` | index members W=(2,) vs (3,) | good error | ValueError: index[1] has shape (3,), where index[0] has (2,): ... one shape W, exactly | **caught** (ValueError, arg named, element named): t3_entries: index[1], of shape (3,), has the axes W = (3,), but W = (2,) (from index[0], shape (2,)) |
| 19 | `t3_entries` | index members W=(1,) vs (2,) | good error | ValueError: same message (not broadcast) | **caught** (ValueError, arg named, element named): t3_entries: index[1], of shape (2,), has the axes W = (2,), but W = (1,) (from index[0], shape (1,)) |
| 20 | `t3_add` | correct call | control |  | control: passes |
| 21 | `t3_add` | mode sizes (4,5,6) + (4,5,7) | opaque/deep error | ValueError: all the input array dimensions except for the concatenation axis must match exactly ... (depth ... | **caught** (ValueError, arg named, element named): t3_add: y.tucker_cores[2], of shape (2, 7), has axis 1 = 7, but N[2] = 6 (from x.tucker_cores[2], shape (2, 6)) |
| 22 | `t3_add` | d = 3 + d = 2 | silent, WRONG | silent, WRONG: returns a T3 with 2 Tucker and 2 TT cores (zip truncation) | **caught** (ValueError, arg named, element n/a): t3_add: y.tucker_cores has len = 2, but d = 3 (from x.tucker_cores) |
| 23 | `t3_add` | x unstacked + y stacked C=(3,) | weak error (no function/argument named) | ValueError: stack_shape mismatch: () vs (3,) (names neither function nor argument) | **caught** (ValueError, arg named, element n/a): t3_add: y.tucker_cores[0] has shape (3, 2, 4), 3 axes: the wrong number for its contract, where C has 0 (from the arguments before it) |
| 24 | `t3_add` | x stacked C=(1,) + y stacked C=(3,) | weak error (no function/argument named) | ValueError: stack_shape mismatch: (1,) vs (3,) | **caught** (ValueError, arg named, element n/a): t3_add: y.tucker_cores[0], of shape (3, 2, 4), has the axes C = (3,), but C = (1,) (from x.tucker_cores[0], shape (1, 2, 4)) |
| 25 | `t3_add` | x stacked C=(2,) + y stacked C=(3,) | weak error (no function/argument named) | ValueError: stack_shape mismatch: (2,) vs (3,) | **caught** (ValueError, arg named, element n/a): t3_add: y.tucker_cores[0], of shape (3, 2, 4), has the axes C = (3,), but C = (2,) (from x.tucker_cores[0], shape (2, 2, 4)) |
| 26 | `t3_add` | y = (tt_cores, tucker_cores) swapped | opaque/deep error | ValueError: stack_shape mismatch: () vs (1,) (misleading) | **caught** (ValueError, arg named, element named): t3_add: y.tt_cores[0] has shape (2, 4): too few axes |
| 27 | `t3_inner_product` | correct call | control |  | control: passes |
| 28 | `t3_inner_product` | mode sizes (4,5,6) vs (4,5,7) | opaque/deep error | ValueError: operands could not be broadcast together with remapped shapes ... (numpy einsum) | **caught** (ValueError, arg named, element named): t3_inner_product: y.tucker_cores[2], of shape (2, 7), has axis 1 = 7, but N[2] = 6 (from x.tucker_cores[2], shape (2, 6)) |
| 29 | `t3_inner_product` | d = 3 vs d = 2 | silent, WRONG | silent, WRONG: returns a scalar for tensors of orders 3 and 2 | **caught** (ValueError, arg named, element n/a): t3_inner_product: y.tucker_cores has len = 2, but d = 3 (from x.tucker_cores) |
| 30 | `t3_inner_product` | stacks C=(1,) vs (3,) | weak error (no function/argument named) | ValueError: stack_shape mismatch: (1,) vs (3,) | **caught** (ValueError, arg named, element n/a): t3_inner_product: y.tucker_cores[0], of shape (3, 2, 4), has the axes C = (3,), but C = (1,) (from x.tucker_cores[0], shape (1, 2, 4)) |
| 31 | `t3_inner_product` | stacks C=(2,) vs (3,) | weak error (no function/argument named) | ValueError: stack_shape mismatch: (2,) vs (3,) | **caught** (ValueError, arg named, element n/a): t3_inner_product: y.tucker_cores[0], of shape (3, 2, 4), has the axes C = (3,), but C = (2,) (from x.tucker_cores[0], shape (2, 2, 4)) |
| 32 | `t3_mult` | stacks C=(1,) vs (3,) | weak error (no function/argument named) | ValueError: stack_shape mismatch: (1,) vs (3,) | **caught** (ValueError, arg named, element n/a): t3_mult: y.tucker_cores[0], of shape (3, 2, 4), has the axes C = (3,), but C = (1,) (from x.tucker_cores[0], shape (1, 2, 4)) |
| 33 | `t3_to_dense` | correct call | control |  | control: passes |
| 34 | `t3_to_dense` | tt_cores[1] leading rank 3, should be 2 | opaque/deep error | ValueError: cannot reshape array of size 30 into shape (2,10) (depth 3) | **caught** (ValueError, arg named, element named): t3_to_dense: x.tt_cores[1], of shape (3, 3, 2), has axis 0 = 3, but r[1] = 2 (from x.tt_cores[0], shape (1, 2, 2)) |
| 35 | `t3_to_dense` | tucker n=4 (tucker_cores[1]) vs tt n=3 | opaque/deep error | ValueError: operands could not be broadcast together with remapped shapes ... (numpy einsum, depth 6) | **caught** (ValueError, arg named, element named): t3_to_dense: x.tt_cores[1], of shape (2, 3, 2), has axis 1 = 3, but n[1] = 4 (from x.tucker_cores[1], shape (4, 5)) |
| 36 | `t3_to_dense` | tucker_cores 2, tt_cores 3 | silent, WRONG | silent, WRONG: shape (4,5), the last TT core dropped | **caught** (ValueError, arg named, element named): t3_to_dense: x.tt_cores has len = 3, but d = 2 (from x.tucker_cores) |
| 37 | `tv_to_dense` | correct call | control |  | control: passes |
| 38 | `tv_to_dense` | frame and variations swapped | opaque/deep error | ValueError: not enough values to unpack (expected 4, got 2) | **caught** (TypeError, arg named, element named): tv_to_dense: frame must be a tuple (D, U, L, R); got a tuple of 2 |
| 39 | `tv_to_dense` | frame has 3 stores | opaque/deep error | ValueError: not enough values to unpack (expected 4, got 3) | **caught** (TypeError, arg named, element named): tv_to_dense: frame must be a tuple (D, U, L, R); got a tuple of 3 |
| 40 | `tv_to_dense` | variations from another base point (ranks) | opaque/deep error | ValueError: operands could not be broadcast together ... (numpy einsum, depth 7) | **caught** (ValueError, arg named, element named): tv_to_dense: variations.V[1], of shape (2, 5), has axis 0 = 2, but nU[1] = 3 (from frame.U[1], shape (2, 3, 2)) |
| 41 | `tv_to_dense` | frame C=(3,), variations unstacked | silent, right | silent, correct: tangent broadcast over C | **caught** (ValueError, arg named, element n/a): tv_to_dense: variations.V[0] has shape (2, 4), 2 axes: the wrong number for its contract, where C has 1 (from the arguments before it) |
| 42 | `tv_to_dense` | frame C=(3,), variations C=(1,) | silent, right | silent, correct: tangent broadcast over C | **caught** (ValueError, arg named, element n/a): tv_to_dense: variations.V[0], of shape (1, 2, 4), has the axes C = (1,), but C = (3,) (from frame.D[0], shape (3, 2, 4)) |
| 43 | `tv_to_dense` | FOR THE FALSE POSITIVE: frame C=(3,), variations unstacked, `broadcast` contract | control |  | control: passes |
| 44 | `tv_to_dense` | FOR THE FALSE POSITIVE: frame C=(3,), variations C=(1,), `broadcast` contract | control |  | control: passes |
| 45 | `tv_to_dense` | FOR THE FALSE POSITIVE: swapped, `broadcast` contract (still caught?) | opaque/deep error | not enough values to unpack | **caught** (TypeError, arg named, element named): tv_to_dense: frame must be a tuple (D, U, L, R); got a tuple of 2 |
| 46 | `tv_retract` | correct call | control |  | control: passes |
| 47 | `tv_retract` | frame and variations swapped | opaque/deep error | ValueError: not enough values to unpack (expected 4, got 2) | **caught** (TypeError, arg named, element named): tv_retract: frame must be a tuple (D, U, L, R); got a tuple of 2 |
| 48 | `tv_retract` | variations from another base point | opaque/deep error | ValueError: numpy concatenate error from tv_to_t3 (depth 3) | **caught** (ValueError, arg named, element named): tv_retract: variations.V[1], of shape (2, 5), has axis 0 = 2, but nU[1] = 3 (from frame.U[1], shape (2, 3, 2)) |
| 49 | `fv_to_t3` | correct call | control |  | control: passes |
| 50 | `fv_to_t3` | index = (True, 7), d=3 | opaque/deep error | IndexError: tuple index out of range (depth 2) | **not caught** |
| 51 | `fv_to_t3` | frame/variations swapped | opaque/deep error | ValueError: not enough values to unpack (expected 4, got 2) | **caught** (TypeError, arg named, element named): fv_to_t3: frame must be a tuple (D, U, L, R); got a tuple of 2 |
| 52 | `fv_to_t3` | index as a bare int 0 | opaque/deep error | TypeError: cannot unpack non-iterable int object | **caught** (TypeError, arg named, element n/a): fv_to_t3: index must be a tuple (is_tt, i); got a int |
| 53 | `tv_probe` | correct call, K=() | control |  | control: passes |
| 54 | `tv_probe` | frame C=(3,), variations C=(1,) | good error | ValueError: sampling_variables: the directions must share one stack of directions K and the frame's stack C... | **caught** (ValueError, arg named, element named): tv_probe: variations.V[0], of shape (1, 2, 4), has the axes C = (1,), but C = (3,) (from frame.D[0], shape (3, 2, 4)) |
| 55 | `tv_probe` | frame C=(3,), variations unstacked | good error | ValueError: same message, V[0] has shape (2, 4) | **caught** (ValueError, arg named, element named): tv_probe: variations.V[0] has shape (2, 4), 2 axes: the wrong number for its contract, where C has 1 (from the arguments before it) |
| 56 | `tv_probe` | frame, variations swapped | good error | ValueError: a corewise point has one form of a direction, the raw one: pass it as core_directions, not vari... | **caught** (TypeError, arg named, element named): tv_probe: frame must be a tuple (D, U, L, R); got a tuple of 2 |
| 57 | `t3_absorb_weights` | correct call | control |  | control: passes |
| 58 | `t3_absorb_weights` | tt_weights len d = 3, not d+1 = 4 | opaque/deep error | IndexError: tuple index out of range (depth 2) | **caught** (ValueError, arg named, element named): t3_absorb_weights: weights.tt_weights has len-1 = 2, but d = 3 (from x0.tucker_cores) |
| 59 | `t3_absorb_weights` | tucker_weights[1] length 4, edge is 3 | opaque/deep error | ValueError: operands could not be broadcast together ... (numpy einsum, depth 4) | **caught** (ValueError, arg named, element named): t3_absorb_weights: weights.tucker_weights[1], of shape (4,), has axis 0 = 4, but n[1] = 3 (from x0.tucker_cores[1], shape (3, 5)) |
| 60 | `t3_absorb_weights` | weights swapped (tt, tucker) | opaque/deep error | ValueError: operands could not be broadcast together ... (numpy einsum) | **caught** (ValueError, arg named, element named): t3_absorb_weights: weights.tucker_weights has len = 4, but d = 3 (from x0.tucker_cores) |
| 61 | `t3_concatenate` | seam rank mismatch (x0 ends at rank 1, x1 starts at 2) | good error | ValueError: First and last TT-ranks inconsistent for concatenation. / 1 = x.tt_ranks[-1] != y.tt_ranks[0] = 2 | **not caught** |
| 62 | `t3_concatenate` | correct call (seam ranks 1 and 1), contract WITHOUT the seam | control |  | control: passes |
| 63 | `ut3_apply` | correct call, ragged ww | control |  | control: passes |
| 64 | `ut3_apply` | ww[1] has width 7, mode size 5 | opaque/deep error | ValueError: pack_vectors: N = 6 is below the width of vectors[1], 7 (depth 5) | **caught** (ValueError, arg named, element named): ut3_apply: ww[1], of shape (3, 7), has axis 1 = 7, but N[1] = 5 (from given) |
| 65 | `ut3_apply` | ww has 2 vectors for d=3 | good error | ValueError: the packed sample must have the frame's d and N: it has shape (2, 3, 6), where d = 3 and N = 6 | **caught** (ValueError, arg named, element n/a): ut3_apply: ww has len = 2, but d = 3 (from x.shape) |
| 66 | `ut3_apply` | packed ww, N = 7 but supercore N = 6 | good error | ValueError: the packed sample must have the frame's d and N: it has shape (3, 3, 7), where d = 3 and N = 6 | **caught** (ValueError, arg named, element n/a): ut3_apply: ww, of shape (3, 3, 7), has axis 2 = 7, but N = 6 (from x.tucker_supercore, shape (3, 3, 6)) |
| 67 | `ut3_apply` | packed ww, leading axis 2, d = 3 | good error | ValueError: same message, shape (2, 3, 6) | **caught** (ValueError, arg named, element n/a): ut3_apply: ww, of shape (2, 3, 6), has axis 0 = 2, but d = 3 (from x.shape) |
| 68 | `ut3_apply` | packed ww, correct (3,3,6), control | control |  | control: passes |
| 69 | `ut3_apply` | masks of wrong shape (d-1 rows) | opaque/deep error | ValueError: operands could not be broadcast together with shapes (2,3,1) (3,1,6) (depth 4) | **caught** (ValueError, arg named, element named): ut3_apply: x.masks.tucker_mask, of shape (2, 3), has axis 0 = 2, but d = 3 (from x.shape) |
| 70 | `ut3_apply` | float (non-bool) tucker mask on clean padding | silent, right | silent, correct on clean padding (HOST/bool enforced only under a jit trace) | **caught** (ValueError, arg named, element named): ut3_apply: x.masks.tucker_mask must have a bool dtype; got float64 |
| 71 | `ut3_apply` | masks are jax arrays (must be host numpy), eager | silent, right | silent, correct (float32); enforced only under a jit trace | **caught** (TypeError, arg named, element named): ut3_apply: x.masks.tucker_mask must be a host (numpy) array, static structure; got a ArrayImpl |
| 72 | `ut3_apply` | garbage in padding, correct masks | control |  | control: passes |
| 73 | `ut3_apply` | garbage in padding + all-True masks (phantom rank) | silent, WRONG | silent, WRONG: differs from t3_apply by 3.4e4 | **not caught** |
| 74 | `ut3_apply` | ragged point (tucker_cores, tt_cores) passed as UT3Data | silent, right | silent, correct: the layer is inferred from the point | **caught** (TypeError, arg named, element named): ut3_apply: x must be a tuple (tucker_supercore, tt_supercore, shape, masks); got a tuple of 2 |
| 75 | `t3_apply` | uniform point passed to the ragged t3_apply | good error | TypeError: t3_apply is the ragged layer's function: ... for a uniform object call ut3_sampling.ut3_apply | **caught** (TypeError, arg named, element n/a): t3_apply: x must be a tuple (tucker_cores, tt_cores); got a tuple of 4 |
