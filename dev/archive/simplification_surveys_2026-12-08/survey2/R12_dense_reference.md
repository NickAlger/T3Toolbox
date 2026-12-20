# R12: is the dense reference readable as the definition?

File: `t3toolbox/backend/reference/sampling_definitions.py` (below `sd:`), 3,529 lines. Tests: `tests/test_sampling_definitions.py`
(below `tsd:`). All line numbers are on branch `graded-messages` as read on 2026-12-08.

**Short answer.** No public body is the definition. Every body is 2 to 11 lines (`sd:1034-3529`) that call a
shared harness: `S = _setting(...)` (builds a complex evaluation grid for jets), a closure or lambda `*_at(i)` handed
to `_each`, a list of "places" from `_frame_form` / `_raw_form` / `_seeded`, a subnetwork einsum from
`_left_side` / `_right_side` / `_trunk`, and `_taylor` to turn grid values back into jet coefficients. The
definition is stated in words in each docstring's first paragraph, and the code transcribes it **one layer down**,
through that harness. The bottom layer (the dense network contractions `_subnetwork`, `_left_side`, `_right_side`,
`_trunk`, `_leaf`, `_tensor`) is good mathematics and should stay. What makes the module hard is the layer above it:
jets carried as a complex grid through every array, the seed built through six helpers, the probe/apply difference
hidden inside helpers, and `Kp` computed by a finite-difference stencil (or jax autodiff) where a two-line exact
formula exists (checked numerically below).

---

## 1. Operations: the 38 public definitions

Notation. Site `j` holds TT core `G_j` over Tucker core `B_j` over input `w_j`. The transfer matrix of a site is
`A_j(G, B) = sum_n G[:, n, :] (B w_j)[n]`. The base point is `(D, L)`; the frame adds `U, R`. "Places" means: sum
over the site where the direction (or the seed) is put. `seed` is `w_tilde`. A jet variable is the polynomial in
`s` obtained with `w_j(s) = sum_k w_j[k] s^k`, returned as Taylor coefficients on the box `F`.

"In place?" asks: can the formula be read in the body without opening another function? "Reach" is the number of
other functions of the module reached (`r12_reach.py`, in this folder), not counting the library's `dense_*`.
The math helpers named are the ones a reader must open to see the formula; the rest of the reach is the harness.

| # | Quantity | Definition in a line | Entry | In place? | Reach | Math helpers to open | Verdict |
|---|---|---|---|---|---|---|---|
| 1 | `w` | `w[i] = ww[i]`; entries: `e_{index_i}` | sd:967 | yes (entries: in `_setting` sd:314) | 5 | none | reads as the mathematics |
| 2 | `w_tilde` | `w_tilde[k] = b[F-1-k]^2 f[F-1-k]^2 (z - y)[F-1-k]`, or the given seed | sd:1038 | no | 21 | `_the_seed`, `_dual_jet`, `_weight_squared`, `_flip`, `_r`, `_z`, `_tensor`, `_dense_sample` | hard to follow (case 2) |
| 3 | `xi` | `xi[i] = D_i w_i` | sd:1127 | no | 7 | `_leaf`, `_taylor` (+`_on_grid` for jets) | followable |
| 4 | `mu` | `mu[i] = 1^T A_0(L,D) ... A_{i-1}(L,D)` | sd:1175 | no | 9 | `_left_side`, `_subnetwork`, `_taylor` | followable |
| 5 | `nu` | `nu[i] = A_i(R,D) ... A_{d-1}(R,D) 1` | sd:1262 | no | 9 | `_right_side`, `_subnetwork`, `_taylor` | followable |
| 6 | `eta` | `eta[i]_n = mu[i]^T U_i[:, n, :] nu[i+1]` (whole network minus leaf `i`, `U` at `i`) | sd:1312 | no | 11 | `_trunk`, `_subnetwork`, `_taylor` | followable |
| 7 | `nu_L` | `nu` with `L` cores | sd:1364 | no | 9 | as `nu` | followable |
| 8 | `eta_D` | trunk at `i` with `L` cores | sd:1413 | no | 10 | as `eta` | followable |
| 9 | `xi_U_dot` | `V_i w_i` | sd:1470 | no | 8 | `_leaf` | followable |
| 10 | `mu_R_dot` | `sum_{j<i} 1^T A_0(L)..A_{j-1}(L) [A_j(H_j,D_j) + A_j(U_j,V_j)] A_{j+1}(R)..A_{i-1}(R)` | sd:1521 | no | 16 | `_frame_form`, `_left_side`, `_subnetwork`, `_taylor` (+`_sum`, `_zeros`, `_bond_size`) | followable with effort |
| 11 | `nu_L_dot` | right of bond `i`, direction at one site `j >= i`, summed; frame form or raw form | sd:1585 | no | 18 | `_either_form`, `_frame_form`, `_raw_form`, `_right_side`, `_subnetwork` | followable with effort; two definitions under one name |
| 12 | `eta_D_dot` | trunk at `i`, direction at one site, summed; frame or raw | sd:1694 | no | 18 | as `nu_L_dot`, with `_trunk`, `_others` | followable with effort |
| 13 | `xi_dot` | `D_dot_i w_i` | sd:1772 | no | 8 | `_leaf` | followable |
| 14 | `mu_dot` | `d/de mu[i]` along `(D_dot, L_dot)`: raw direction at one site `j < i`, summed | sd:1823 | no | 16 | `_raw_form`, `_left_side`, `_subnetwork` | followable with effort |
| 15 | `xi_tilde` | probe: `D_i seed_i`; apply, entries: 0 | sd:1899 | no | 26 | `_the_seed` chain, `_at_nodes`, `_leaf` | hard (the seed) |
| 16 | `mu_tilde` | probe: seed in place of one input `k < i`, summed; apply, entries: 0 | sd:1963 | no | 32 | seed chain, `_at_nodes`, `_seeded`, `_times`, `_left_side`, `_subnetwork` | hard to follow |
| 17 | `nu_tilde` | probe: seed in place of one input `k >= i`, summed; apply/entries: `seed * nu[i]` | sd:2033 | no | 32 | as `mu_tilde`, `_right_side` | hard to follow |
| 18 | `eta_tilde` | trunk (U at `i`) with seed in place of one input `k != i`; apply/entries: `seed * eta[i]` | sd:2120 | no | 32 | as above, `_trunk` | hard to follow |
| 19 | `nu_L_tilde` | `nu_tilde` with `L` cores | sd:2187 | no | 32 | as `nu_tilde` | hard to follow |
| 20 | `eta_D_tilde` | `eta_tilde` with `L` at `i` | sd:2253 | no | 32 | as `eta_tilde` | hard to follow |
| 21 | `xi_tilde_dot` | probe: `D_dot_i seed_i`; apply/entries: 0 | sd:2328 | no | 26 | as `xi_tilde` | hard (the seed) |
| 22 | `mu_tilde_dot` | raw direction at `j < i` and seed at `k < i`, double sum; apply/entries: 0 | sd:2390 | no | 33 | seed chain, `_raw_form`, `_seeded`, `_times`, `_left_side` | hard to follow |
| 23 | `nu_L_tilde_dot` | raw direction at `j >= i`, seed at `k >= i`; apply/entries: `seed * nu_L_dot[i]` (raw) | sd:2467 | no | 33 | as above | hard to follow |
| 24 | `eta_D_tilde_dot` | trunk at `i`, raw direction at `j`, seed at `k != i`; apply/entries: `seed * eta_D_dot[i]` | sd:2543 | no | 33 | as above, `_trunk`, `_others` | hard to follow (case 1) |
| 25 | `z` | probe `z[i] = T x_{j != i} w_j`; apply `T x_j w_j`; entries `T[index]` | sd:2627 | no | 10 | `_z`, `_tensor`, `_dense_sample`, then the library's `dense_*` | followable; leaves the module |
| 26 | `r` | `z - y` | sd:2725 | no | 16 | `_r`, `_z`, `_map_type_of_z` | followable |
| 27 | `Jp` | sampling of `sum_j T(L..H_j..R; D) + T(L..U_j..R; D with V_j)` | sd:2772 | no | 14 | `_Jp`, `_frame_form`, `_tensor`, `_dense_sample` | followable |
| 28 | `g` | `(V_tilde, H_tilde) = J^T seed`, `J: (V, H) -> Jp` | sd:2835 | no | 26 | `_jacobian_transpose`, `_basis`, `_pair`, `_flip`, seed chain | followable with effort |
| 29 | `JtJp_seed` | `flip(b^2 f^2 Jp)` | sd:2900 | no | 21 | `_dual_jet`, `_weight_squared`, `_flip`, `_Jp` | followable with effort |
| 30 | `JtJp` | `J^T JtJp_seed` | sd:2955 | no | 24 | as `g` and `JtJp_seed` | followable with effort |
| 31 | `Kp` | `d^2/d(B,G)^2 <seed, z(B,G)>` at `(D,L)` applied to `(D_dot, L_dot)` | sd:3013 | no | 30 | `_Kp`, `_Kp_by_finite_differences`, `_Kp_by_jax`, `_objective`, `_pair`, `_basis`, seed chain | hard to follow (case 3) |
| 32 | `V_tilde` | block of `g` | sd:3084 | no | 26 | as `g` | followable with effort |
| 33 | `H_tilde` | block of `g` | sd:3140 | no | 26 | as `g` | followable with effort |
| 34 | `V_tilde_dot` | block of `Kp` (shape of `D`, not `V`) | sd:3200 | no | 30 | as `Kp` | hard to follow |
| 35 | `H_tilde_dot` | block of `Kp` (shape of `L`, not `H`) | sd:3261 | no | 30 | as `Kp` | hard to follow |
| 36 | `f` | `1/2 sum b^2 f^2 r^2` | sd:3338 | top formula yes (sd:3397) | 18 | `_r`, `_weight_squared` | followable |
| 37 | `r_block_sumsq` | `sum over W and edge of b^2 f^2 r^2`, per block | sd:3402 | top formula yes (sd:3472-3474) | 18 | `_r`, `_weight_squared` | followable |
| 38 | `Jp_norm_sq` | `sum b^2 f^2 Jp^2` | sd:3479 | top formula yes (sd:3527) | 18 | `_Jp`, `_weight_squared` | followable |

**Count.** One of 38 (`w`) can be read without opening another function. Three more (`f`, `r_block_sumsq`,
`Jp_norm_sq`) show their final formula in place but stand on `_r` or `_Jp` and on `_weight_squared`. The other 34
need from 2 (`xi`: `_leaf`, `_taylor`) to about 8 math helpers, inside a reach of 7 to 33 functions of the module.

---

## 2. Helpers

66 = 46 module-level + 20 nested (plus the dataclass `_Setting`, sd:234). Class per the brief (M sub-step, F
fragment, P plumbing, V validation, D duplicate route). "Name" is test 4: does it say what the thing is to a
mathematician?

### Module-level (46)

| Name | sd: | Lines | Callers | What it does | Class | Name |
|---|---|---|---|---|---|---|
| `_read_jet_shape` | 215 | 16 | 1 | checks `order` is a tuple of ints >= 0 | V | ok |
| `_setting` | 253 | 71 | 38 | reads all common args, validates them, builds unit vectors for entries, clips jets, builds the complex grid of roots of unity and evaluates the inputs on it | P + V | no ("setting" is a role) |
| `_complex` | 326 | 8 | 1 | host constants to a complex array of the right backend and precision | P | ok |
| `_on_grid` | 336 | 19 | 3 | value of a jet at the grid nodes, `sum_k jet[k] s^k` | M | fair |
| `_taylor` | 357 | 21 | 37 | Taylor coefficients from grid values by DFT, sliced to a box | M | ok |
| `_each` | 380 | 12 | 28 | the variable at `i`, or the tuple over all `i` when `i` is None | P | no |
| `_per_mode` | 394 | 12 | 5 | the same for outputs of the type of `z`, by kind | P | no |
| `_no_index` | 408 | 3 | 6 | raises if `i` given | V | ok |
| `_need` | 413 | 5 | 20 | raises if an argument is None | V | ok |
| `_swap` | 420 | 3 | 6 | list copy with entry `j` replaced | P | ok |
| `_others` | 425 | 3 | 9 | `[j for j != i]` | P | ok |
| `_einsum` | 443 | 15 | 2 | `einsum(..., optimize='greedy')` on numpy or jax | P | ok |
| `_subnetwork` | 460 | 30 | 3 | builds and runs the one einsum of a part of the network (TT cores of some sites, leaves of some sites, the end ones) | M | ok |
| `_left_side` | 492 | 12 | 9 | left of bond `i` | M | ok |
| `_right_side` | 506 | 13 | 10 | right of bond `i` | M | ok |
| `_trunk` | 521 | 10 | 11 | whole network but leaf `i` | M | ok |
| `_leaf` | 533 | 7 | 7 | `B w` | M | ok |
| `_tensor` | 542 | 16 | 4 | dense tensor of a network | M | ok |
| `_zeros` | 560 | 6 | 28 | the zero of an empty sum, of grid shape | P | no |
| `_bond_size` | 568 | 3 | 16 | size of bond `i`, for `_zeros` | P | ok |
| `_frame_form` | 577 | 15 | 4 | list of networks `(tt, tucker)`, one per place of the frame-form direction | M | fair (a defined term in the module docstring) |
| `_raw_form` | 594 | 15 | 9 | the same for the raw direction | M | fair |
| `_either_form` | 611 | 14 | 4 | picks raw or frame form by which keyword is given | P (a flag) | no |
| `_seeded` | 627 | 12 | 16 | list of `(inputs, factor)`, one per place of the seed; probe replaces an input, apply/entries multiply by the seed | M + P (kind branch) | no |
| `_times` | 641 | 5 | 16 | multiplies by `factor` unless it is None | P | no |
| `_sum` | 648 | 8 | 28 | a sum with a given zero | P | ok |
| `_dense_sample` | 662 | 10 | 4 | calls the library's `dense_probe` or `dense_apply` by kind | P | fair |
| `_z` | 674 | 6 | 2 | `z` of the base point | M | ok |
| `_Jp` | 682 | 4 | 4 | the sampled dense tangent tensor | M | ok |
| `_r` | 688 | 7 | 4 | `z - y`, with a shape check | M + V | ok |
| `_map_type_of_z` | 697 | 6 | 7 | apply a function mode by mode (probe) or once (others) | P | no |
| `_modes_of_data` | 705 | 20 | 2 | checks a data-space object has the probe/apply form | V | no |
| `_check_data_space` | 727 | 17 | 3 | shape rule for `y` and the full weight | V | ok |
| `_check_block_weight` | 746 | 14 | 1 | shape rule for the block weight | V | ok |
| `_weight_squared` | 762 | 23 | 5 | `b^2 f^2` broadcast to one array of the type of `z`; calls both checks | M + V | ok |
| `_flip` | 787 | 4 | 3 | reverses every jet axis | M | ok |
| `_dual_jet` | 793 | 9 | 3 | `flip(b^2 f^2 jet)` | M | ok |
| `_the_seed` | 804 | 15 | 17 | `w_tilde` if given, else `_dual_jet(_r(...))` | P | fair |
| `_at_nodes` | 821 | 11 | 10 | the seed on the grid (wraps `_on_grid` per mode) | P | no |
| `_pair` | 834 | 16 | 2 | corner coefficient of seed times jet, summed over samples (and modes, edge) | M | ok |
| `_basis` | 852 | 8 | 3 | the unit cores of a shape, stacked | M | ok |
| `_jacobian_transpose` | 862 | 20 | 4 | applies `(V,H) -> Jp` to each unit direction and pairs with the seed | M | ok |
| `_objective` | 891 | 8 | 3 | `phi(B, G) = <seed, z(B, G)>` | M | ok |
| `_Kp_by_finite_differences` | 901 | 32 | 1 | `Kp` by a `2d`-point central-difference stencil of the gradient | M (an algorithm, not a definition) | ok |
| `_Kp_by_jax` | 935 | 16 | 1 | `Kp` by `jax.jvp(jax.grad(phi))` | D (second route) | ok |
| `_Kp` | 953 | 7 | 3 | picks the route by whether any array is jax | P | ok |

### Nested (20)

| Name | sd: | Lines | What | Class |
|---|---|---|---|---|
| `eta_at`, `mu_R_dot_at`, `nu_L_dot_at`, `eta_D_dot_at`, `mu_dot_at`, `xi_tilde_at`, `mu_tilde_at`, `nu_tilde_at`, `eta_tilde_at`, `nu_L_tilde_at`, `eta_D_tilde_at`, `xi_tilde_dot_at`, `mu_tilde_dot_at`, `nu_L_tilde_dot_at`, `eta_D_tilde_dot_at` (15) | 1359 ... 2614 | 2 to 5 | the definition itself at index `i`, nested so that `_each` can call it | M (the definition), nested as plumbing |
| `_r.residual` | 691 | 3 | check and subtract | F |
| `_at_nodes.at_nodes` | 827 | 4 | `asarray` then `_on_grid` | P |
| `_pair.pair` | 842 | 6 | flip back, move the mode edge, tensordot | F |
| `_Kp_by_finite_differences.gradient` | 921 | 6 | the gradient at `(D, L) + e (D_dot, L_dot)` | F |
| `r_block_sumsq.sumsq` | 3472 | 3 | the weighted sum of one mode | F |

**Counts.** M 37 (22 module-level, of which 6 are the dense network contractions; 15 are the nested definition
bodies), P 18, V 6, F 4, D 1, X 0. So of the 51 helpers that are not the definitions themselves, 29 are plumbing,
validation, fragments or a second route.

**What the helpers are for**, grouped:

| Purpose | Helpers | Needed by a reader? |
|---|---|---|
| Dense network contractions | `_subnetwork`, `_left_side`, `_right_side`, `_trunk`, `_leaf`, `_tensor`, `_einsum` | yes: these are the definitions' vocabulary, and good |
| Jets (complex grid + DFT) | `_setting` (grid part, sd:317-322), `_on_grid`, `_complex`, `_taylor`, `_at_nodes`, `at_nodes` | the idea yes; the threading no |
| The places of a direction or seed | `_frame_form`, `_raw_form`, `_either_form`, `_seeded`, `_times`, `_swap`, `_others` | yes as an idea (a dot variable is a sum over places); the list-of-tuples encoding no |
| Empty sums | `_sum`, `_zeros`, `_bond_size` | no |
| Index or tuple, kind polymorphism | `_each`, `_per_mode`, `_map_type_of_z`, `_dense_sample` | no |
| The seed and weights | `_the_seed`, `_dual_jet`, `_weight_squared`, `_flip`, `_r`, `residual` | the formula yes; the six-way split no |
| Pairing, Jacobian, second derivative | `_pair`, `pair`, `_basis`, `_jacobian_transpose`, `_objective`, `_Kp*`, `gradient` | yes for `_jacobian_transpose`/`_objective`; the `Kp` routes are an algorithm where a definition exists |
| Validation | `_read_jet_shape`, `_need`, `_no_index`, `_modes_of_data`, `_check_data_space`, `_check_block_weight`, most of `_setting` | no |
| Stacks | none: `K` and `C` are not supported (sd:128); `W` rides along as `...` in every einsum | n/a |
| Uniform layout | none (sd:129) | n/a |

---

## 3. Depth 10

The deepest chain (from `entry_fragmentation.csv`, `Kp`, depth 10, 7 modules):

```
Kp                          sd:3013
 -> _Kp                     sd:953     route by array type
 -> _Kp_by_finite_differences sd:901   the 2d-point stencil
 -> gradient (nested)       sd:921     the gradient at (D,L) + e (D_dot,L_dot)
 -> _objective              sd:891     phi = <seed, z(B,G)>
 -> _dense_sample           sd:662     by kind
 -> probing.dense_probe     probing.py:534
 -> probing._require_per_mode probing.py:429
 -> packing._ragged_refusal_end packing.py:184
 -> packing._given          packing.py:163
```

At the bottom is **the formatting of an error message** for a sample that is not a tuple of arrays, a condition
`_setting` has already refused at sd:287-293. Within the module the chain is 8 deep
(`Kp -> _Kp -> _Kp_by_finite_differences -> gradient -> _objective -> _pair -> pair -> _flip`).

Why so deep: four mathematical layers stacked where one formula would do (second derivative = difference of
gradients; gradient = objective with a basis core; objective = pairing of a sampled tensor; pairing = flip and
tensordot), plus two dispatch layers (`_Kp` by array type, `_dense_sample` by kind), plus the library's own
validation inside `dense_probe`. Case 3 below shows that `Kp` has an exact closed form that removes the top three
layers.

The other deep entries (`w_tilde`, every tilde variable, `g`: depth 9) go through `_the_seed -> _r -> _z ->
_dense_sample -> dense_probe -> ...` to the same validation bottom.

---

## 4. Has it grown its own abstraction?

Yes, a small framework, though not a registry or a name dispatcher. There is no `getattr` in the module (the test
guard forbids it, tsd:1496-1499); `getattr` appears only in doctests (sd:2443, sd:3314) and in the tests, which loop
over the 38 names. The framework a reader must learn before reading any one definition:

1. **The one signature.** Every public function takes the same 11 parameters, enforced by
   `test_every_function_has_the_same_arguments` (tsd:1573-1588). For `mu` (sd:1175-1189):

   ```python
   def mu(
           kind:             str,                               # 'probe' | 'apply' | 'entries'
           frame:            typ.Tuple,                         # (D, U, L, R), each len=d
           sample:           typ.Any,                           # ww (input jets, F_in_i+W+(Ni,)) | index (entries)
           i:                typ.Optional[int] = None,          # the bond, 0 .. d; None = every bond
           order:            typ.Tuple[int, ...] = (),          # the jet shape (n_1, ..., n_m); F = (n_1 + 1, ...)
           *,
           variations:       typ.Optional[typ.Tuple] = None,    # (V, H), elm_shapes (nUi,Ni), (rLi,nDi,rR(i+1))
           core_directions:  typ.Optional[typ.Tuple] = None,    # (D_dot, L_dot), the shapes of D and L
           y:                typ.Optional[typ.Any] = None,      # the data, z's shape exactly: probe len=d, F+W+(Ni,)
           block_weight:     typ.Optional[typ.Any] = None,      # one per block: probe (d,)+F, apply F, entries ();
                                                                #   None = ones
           full_weight:      typ.Optional[typ.Any] = None,      # z's shape, each W axis 1 or W's size; None = ones
           w_tilde:          typ.Optional[typ.Any] = None,      # a seed of the type of z, stored flipped
   ) -> typ.Union[NDArray, typ.Tuple[NDArray, ...]]:            # mu[i]. shape=F+W+(rLi,)
   ```

   `mu` reads 5 of these; 6 are accepted and silently ignored (sd:125: "A function reads only the arguments its
   variable depends on"). To reach the formula a reader skips these 15 lines and a 67-line docstring
   (sd:1190-1257), and arrives at:

   ```python
   S = _setting(kind, frame, sample, order)
   return _each(i, range(S.d + 1), lambda i: _taylor(S, _left_side(S.L, S.D, S.inputs, i)), 'mu')
   ```

   which needs `_setting` (what is `S.inputs`? the inputs evaluated on a complex grid, leading axes `G + W`,
   sd:249), `_each`, `_taylor`, `_left_side`, `_subnetwork`.

2. **The setting `S`** (sd:234-250, built by `_setting`, 71 lines): every array in every definition carries the
   grid axes `G` of the jet evaluation and is complex when there are jets. Each definition ends with `_taylor`.
3. **Places as data**: a dot variable is a comprehension over a list of `(tt, tucker)` networks from
   `_frame_form`/`_raw_form`; a tilde variable over `(inputs, factor)` pairs from `_seeded`, with `factor` None for
   probe and the seed for apply/entries, consumed by `_times`; an empty sum is `_sum(terms, _zeros(S, _bond_size(...)))`.
4. **Kind polymorphism** inside helpers: `_seeded`, `_per_mode`, `_map_type_of_z`, `_dense_sample`, `_pair`,
   `_modes_of_data`.
5. **`_einsum`** (sd:443-457): a private wrapper with `optimize='greedy'`. Its docstring gives a real reason (jax
   0.4.30's default `'optimal'` path search never finished on a four-site network). It is small and justified; it
   could be one line, `xnp.einsum(s, *ops, optimize='greedy')`, since both numpy and jax accept that keyword.

---

## 5. Independence

Imports (sd:150-153): `probing`, `apply`, `entries`, and `from common import *`. What it calls of the library:

| Library function | Called at | Used for which definitions | Independent of the engine? |
|---|---|---|---|
| `probing.dense_probe` | sd:670 (`_dense_sample`) | probe `z`, `r`, `Jp`, `JtJp_seed`, `JtJp`, `g`, `V_tilde`, `H_tilde`, `Kp`, `V_tilde_dot`, `H_tilde_dot`, `f`, `r_block_sumsq`, `Jp_norm_sq`; and, through `_the_seed -> _r`, `w_tilde` and all 10 tilde and tilde-dot edge variables whenever the seed is made from `y` | yes, from the engine: `dense_probe -> _dense_jet` (probing.py:464-531) contracts a dense tensor mode by mode with a Cauchy product over jet slots and never reaches `sampling_variables` |
| `apply.dense_apply` | sd:671 | the same list for **both** apply and entries (entries is apply at unit vectors), except `z`/`r` of entries | as above (`apply.py:494-495` calls `probing._dense_jet`) |
| `entries.dense_entries` | sd:678 | entries `z`, `r`, and seeds made from `y` | yes: indexing (entries.py:523) |
| `get_backend`, `tree_contains_jax`, `tree_to_jax`, `NDArray`, `jax_available` (common) | throughout | array module dispatch, `Kp` by jax | plumbing; no mathematics |

The guard `independence_violations` (tsd:1502-1560) enforces exactly this set by AST.

**Verdict.** The reference is independent of the engine it is an oracle for. It is not independent of the
`dense_*` functions, which are the library's other dense ground truth; those are tested separately against
hand-written einsums (tsd:1895-1960). Two consequences worth seeing:

- **Two jet methods in one oracle.** Edge variables get their jets from the module's own grid-and-DFT
  (`_on_grid`, `_taylor`); every output (`z`, `Jp`, `g`, `Kp`, the seed) gets them from `dense_probe`'s Cauchy
  product. A reader meets both. They are tied together only indirectly (for example `Jp` against `mu_R_dot[d]`).
- **A rule written twice.** `_read_jet_shape` (sd:215-230) restates the library's `contractions._read_order` "since
  this module shares no code with the library but the dense functions" (sd:220-221), while `dense_probe` then reads
  the same `order` again with `_read_order` (probing.py:481).

Writing `z` in the module (one einsum of `_tensor` with the inputs, lifted to jets like everything else) would
remove the `dense_*` dependence and the second jet method. That costs about 15 lines.

---

## 6. The three hardest definitions

### Case 1. The tilde-dot edge variables (`eta_D_tilde_dot`, and with it the other 11 dot, tilde and tilde-dot variables)

**Mathematics.** Probe: `eta_D_tilde_dot[i] = sum_j sum_{k != i}` (the trunk above Tucker edge `i`, all `L` cores
over `D` cores, with the raw direction at site `j` (`L_dot[j]` over `D[j]`, or `L[j]` over `D_dot[j]` when `j != i`),
and the seed in place of input `k`). Apply and entries: `seed * eta_D_dot[i]` (raw form). With jets: the Taylor
coefficients in `s` of that expression with `w_j(s)` and `seed(s)`.

**Current code** (sd:2610-2619, then what it reaches):

```python
S = _setting(kind, frame, sample, order)
_need(core_directions, 'eta_D_tilde_dot', 'core_directions (D_dot, L_dot)')
seed_M = _at_nodes(S, _the_seed(S, sample, y, block_weight, full_weight, w_tilde, 'eta_D_tilde_dot'))

def eta_D_tilde_dot_at(i):
    terms = [_times(_trunk(tt, tucker, inputs, i), factor)
             for tt, tucker in _raw_form(S, core_directions, range(S.d), _others(S.d, i))
             for inputs, factor in _seeded(S, seed_M, _others(S.d, i), True)]
    return _taylor(S, _sum(terms, _zeros(S, S.D[i].shape[0])))
return _each(i, range(S.d), eta_D_tilde_dot_at, 'eta_D_tilde_dot')
```

```python
# _seeded, sd:636-638: where the seed goes, by kind
if S.kind == 'probe':
    return [(_swap(S.inputs, k, seed_M[k]), None) for k in leaf_sites]
return [(S.inputs, seed_M)] if has_right_end else []
# _raw_form, sd:604-608: where the direction goes
for j in sites:
    networks.append((_swap(S.L, j, L_dot[j]), S.D))
    if j in leaf_sites:
        networks.append((S.L, _swap(S.D, j, D_dot[j])))
# _times, sd:645
return value_MX if factor_M is None else value_MX * factor_M[..., None]
```

**What makes it hard.** Openings: 33 functions reached, 8 math helpers (seed chain, `_at_nodes`, `_raw_form`,
`_seeded`, `_times`, `_trunk`, `_subnetwork`, `_taylor`). The double sum over places is a nested comprehension
over two helper-built lists. The probe/apply difference, which is mathematics (the seed replaces an input, or
multiplies the end of the chain), is hidden inside `_seeded` and encoded as `factor = None`, then undone by
`_times`. The positional `True` (has the subnetwork a right end?) is a flag. Every array is a complex grid array
(`S.inputs`, `seed_M`), so the reader must know the grid trick to know what `terms` holds. The same pattern,
with small changes, is in 12 functions (sd:1578-2619).

**Rewrite sketch.** Two ideas: (a) jets become one outer step, so each definition is written for plain real inputs;
(b) the places and the kind are loops and an `if` in the definition.

```python
def jet_coefficients(value, polynomials, order, sizes=None):
    '''The Taylor coefficients, on the box F = order + 1 (or on `sizes`), of s -> value(*[p(s) for p in polynomials]),
    where a polynomial is a jet, p(s) = sum_k p[k] s^k. Along s_j the value has degree below M_j, so its values at
    the M_j-th roots of unity give its coefficients by the discrete Fourier transform. No jets: value(*polynomials).'''
    m = len(order)
    if m == 0:
        return value(*polynomials)
    grid = grid_sizes(polynomials, order)                                 # M_j = d (a_j - 1) + n_j + 1, as today
    nodes = [np.exp(2j * np.pi * np.arange(M_j) / M_j) for M_j in grid]
    values = [value(*[at(p, s) for p in polynomials]) for s in itertools.product(*nodes)]
    values_GX = xnp.reshape(xnp.stack(values), grid + values[0].shape)
    coefficients_GX = xnp.fft.fftn(values_GX, axes=tuple(range(m))) / math.prod(grid)
    box = sizes if sizes is not None else tuple(n + 1 for n in order)
    return coefficients_GX[tuple(slice(0, f) for f in box)].real


def eta_D_tilde_dot(kind, frame, sample, i, order=(), *, core_directions, seed):
    D, U, L, R = frame
    D_dot, L_dot = core_directions
    d = len(D)

    def value(w, c):                                   # w: the inputs at one s, W+(Ni,); c: the seed at that s
        total_Wn = 0.0
        for j in range(d):                             # the site of the direction
            moved = [(swap(L, j, L_dot[j]), D)]        # L_dot[j] over D[j]
            if j != i:                                 # the leaf of site i is not in the trunk
                moved.append((L, swap(D, j, D_dot[j])))
            for tt, tucker in moved:
                if kind == 'probe':                    # the seed takes the place of one input
                    for k in range(d):
                        if k != i:
                            total_Wn = total_Wn + trunk(tt, tucker, swap(w, k, c[k]), i)
                else:                                  # apply, entries: the seed multiplies the ones at bond d
                    total_Wn = total_Wn + c[..., None] * trunk(tt, tucker, w, i)
        return total_Wn

    return jet_coefficients(value, (inputs(kind, sample), seed), order)
```

`trunk`, `left_side`, `right_side`, `leaf`, `tensor` stay as today (the einsum builder is the right vocabulary).
`inputs(kind, sample)` is the sample as input jets (unit vectors for entries). Every quantity, the `W` stack, every
jet shape and both forms of the direction are kept; the seed (with its weights) is case 2.

**Cost.** About 12 lines per edge variable instead of 6 to 10, so about 100 more lines over the 12 dot, tilde and
tilde-dot functions; the "for j / moved" loop is repeated in 9 functions and the "seed in place of input k" loop in
9. Removed: `_Setting`, `_each` (or kept as the only plumbing), `_seeded`, `_times`, `_either_form`, `_at_nodes`,
`at_nodes`, `_zeros`, `_bond_size`, `_sum`, the 15 nested `*_at`. Speed: a Python loop over the grid nodes (`prod_j
M_j` evaluations) where today the grid is one batch axis of each einsum; jet cases in the tests would be slower,
by a factor I have not measured (for one jet variable with `d = 4`, two-slot inputs and `n = 3`, `M = 8`). A
middle way keeps the grid as a batch axis (as today) but in one place, `jet_coefficients`, rather than in
`S.inputs` everywhere. Unsure: whether the separate `sizes` of `xi`, `xi_dot`, `xi_U_dot` (the input's own jet size,
sd:1172) need anything more than passing `sizes`.

### Case 2. The seed (`w_tilde`), on which every tilde variable, `g` and `Kp` stand

**Mathematics.** `w_tilde[k] = b[F-1-k]^2 · f[F-1-k]^2 · (z - y)[F-1-k]` for each multi-index `k` (per mode for
probe), or the given `w_tilde`. `b` is the block weight row of the mode, `f` the full weight.

**Current code.** The body (sd:1118-1119) and the six helpers it opens:

```python
S = _setting(kind, frame, sample, order)
return _per_mode(S, i, _the_seed(S, sample, y, block_weight, full_weight, w_tilde, 'w_tilde'), 'w_tilde')
# _the_seed, sd:815-818
if w_tilde is not None:
    return w_tilde
y = _need(y, name, 'the data y (with optional weights), or a seed w_tilde')
return _dual_jet(S, _r(S, sample, y), block_weight, full_weight)
# _dual_jet, sd:800-801
return _map_type_of_z(S, lambda i, jet_TX: _flip(S, _weight_squared(S, block_weight, full_weight, i, jet_TX.shape)
                                                 * jet_TX), jet)
# _weight_squared, sd:772-784 (two checks inside)
squared = 1.0
if block_weight is not None:
    _check_block_weight(S, block_weight)
    row = xnp.asarray(block_weight if i is None else block_weight[i])
    squared = xnp.reshape(row ** 2, tuple(row.shape) + (1,) * (len(shape) - m))
if full_weight is not None:
    f_X = _modes_of_data(S, full_weight, 'the full weight')
    f_X = xnp.asarray(f_X if i is None else f_X[i])
    _check_data_space('the full weight', i, f_X.shape, shape, tuple(range(m, len(S.M))))
    squared = squared * f_X ** 2
# _r, sd:691-694
def residual(i, z_TX, y_TX):
    _check_data_space('the data y', i, np.shape(y_TX), np.shape(z_TX), ())
    return z_TX - y_TX
return _map_type_of_z(S, residual, _z(S, sample), _modes_of_data(S, y, 'the data y'))
```

**What makes it hard.** A one-line formula reached through 21 functions at depth 5 in the module (9 with the
library). Validation interleaved in the arithmetic (`_weight_squared` checks both weights, `residual` checks `y`)
and done again per mode and per call. Kind polymorphism by `_map_type_of_z` with `i = None` meaning "not probe".
`_weight_squared` is called separately by `_dual_jet`, `f`, `r_block_sumsq`, `Jp_norm_sq`, each re-validating.

**Rewrite sketch.**

```python
def w_tilde(kind, frame, sample, order=(), *, y, block_weight=None, full_weight=None):
    '''w_tilde[k] = b[F-1-k]**2 f[F-1-k]**2 (z - y)[F-1-k]: the residual, weighted, flipped on every jet axis.'''
    check_data(kind, order, z_shapes, y, block_weight, full_weight)      # every structural rule, once, up front
    m = len(order)
    zz = z(kind, frame, sample, order=order)
    per_mode = kind == 'probe'                                           # probe: d arrays; apply, entries: one
    seeds = []
    for i, (z_i, y_i) in enumerate(zip(zz, y) if per_mode else [(zz, y)]):
        r_i = z_i - y_i                                                  # F + W (+ (Ni,))
        b2 = 1.0 if block_weight is None else on_jet_axes((block_weight[i] if per_mode else block_weight) ** 2, r_i)
        f2 = 1.0 if full_weight is None else (full_weight[i] if per_mode else full_weight) ** 2
        seeds.append(flip(b2 * f2 * r_i, m))                             # slot k <- slot F-1-k
    return tuple(seeds) if per_mode else seeds[0]
```

**Cost.** The loop over modes appears also in `f`, `r_block_sumsq`, `Jp_norm_sq`, `JtJp_seed` (4 more, about 6
lines each). `check_data` keeps every structural rule the module has today, but runs once. Nothing about weights
or jets is lost. Unsure: the full weight's broadcast `W` axes are handled by numpy broadcasting here, as today
(sd:782 allows 1).

### Case 3. `Kp` (and `V_tilde_dot`, `H_tilde_dot`)

**Mathematics.** `phi(B, G) = <seed, z(B, G)>` is linear in each core separately, because each core appears once in
the network. So its second derivative pairs two **different** cores, and the second derivative in one core is zero:

```
Kp_B[i] = sum_{j != i} phi(B: E at i, D_dot at j; G: L)  +  sum_j phi(B: E at i; G: L_dot at j)
Kp_G[i] = sum_{j != i} phi(B: D; G: E at i, L_dot at j)  +  sum_j phi(B: D_dot at j; G: E at i)
```

with `E` the stack of unit cores at site `i` and every other core from `(D, L)`.

**Current code** (sd:3078-3081 and the route helpers):

```python
_no_index(i, 'Kp')
S = _setting(kind, frame, sample, order)
return _Kp(S, _the_seed(S, sample, y, block_weight, full_weight, w_tilde, 'Kp'),
           _need(core_directions, 'Kp', 'core_directions (D_dot, L_dot)'))
# _Kp, sd:957-959: route by array type
if tree_contains_jax((S.D, S.L, S.ww, seed, core_directions)):
    return _Kp_by_jax(S, seed, core_directions)
return _Kp_by_finite_differences(S, seed, core_directions)
# _Kp_by_finite_differences, sd:916-932
D_dot, L_dot = core_directions
d, h = S.d, 1.0 / S.d
stencil = [(-1.0) ** (k + 1) * math.factorial(d) ** 2 / (k * math.factorial(d - k) * math.factorial(d + k))
           for k in range(1, d + 1)]                        # f'(0) = sum_k stencil[k] (f(k h) - f(-k h)) / h
def gradient(e):
    tucker = [B + e * B_dot for B, B_dot in zip(S.D, D_dot)]
    tt = [G + e * G_dot for G, G_dot in zip(S.L, L_dot)]
    V_blocks = [_objective(S, seed, _swap(tucker, i, _basis(S.D[i].shape, S.D[i])), tt) for i in range(d)]
    H_blocks = [_objective(S, seed, tucker, _swap(tt, i, _basis(S.L[i].shape, S.L[i]))) for i in range(d)]
    return V_blocks + H_blocks
blocks = None
for k, c_k in zip(range(1, d + 1), stencil):
    terms = [(c_k / h) * (plus - minus) for plus, minus in zip(gradient(k * h), gradient(-k * h))]
    blocks = terms if blocks is None else [block + term for block, term in zip(blocks, terms)]
return tuple(blocks[:d]), tuple(blocks[d:])
# _Kp_by_jax, sd:945-950
gradient = jax.grad(lambda cores: _objective(S, seed, cores[0], cores[1]))
...
V_blocks, H_blocks = jax.jvp(gradient, (cores,), (directions,))[1]
```

**What makes it hard.** Depth 10 (section 3). Two routes for one quantity, chosen by array type. A factorial
stencil whose exactness rests on a degree argument in the docstring (sd:911-915). The reader must verify a
numerical-analysis fact to trust a definition.

**Rewrite sketch.** Exact, one route, numpy and jax alike:

```python
def Kp(kind, frame, sample, order=(), *, core_directions, seed):
    '''The second derivative of phi(B, G) = <seed, z(B, G)> at (D, L), applied to (D_dot, L_dot). phi is linear in
    each core, so the second derivative pairs two different cores.'''
    D, U, L, R = frame
    D_dot, L_dot = core_directions
    d = len(D)
    phi = lambda tucker, tt: pair(kind, seed, sample_dense(kind, tensor(tt, tucker), sample, order))
    V_tilde_dot, H_tilde_dot = [], []
    for i in range(d):
        E_D, E_L = unit_cores(D[i]), unit_cores(L[i])          # the basis of site i's cores, on leading axes
        V_tilde_dot.append(sum(phi(swap(swap(D, i, E_D), j, D_dot[j]), L) for j in range(d) if j != i)
                           + sum(phi(swap(D, i, E_D), swap(L, j, L_dot[j])) for j in range(d)))
        H_tilde_dot.append(sum(phi(D, swap(swap(L, i, E_L), j, L_dot[j])) for j in range(d) if j != i)
                           + sum(phi(swap(D, j, D_dot[j]), swap(L, i, E_L)) for j in range(d)))
    return tuple(V_tilde_dot), tuple(H_tilde_dot)
```

**Checked.** `kp_check.py` (this folder) computes these sums with the module's own `_objective`, `_basis`,
`_swap` and compares with `sdef.Kp` for probe and apply, `d = 3`, jets `order = (2,)`, a boundary rank of 2:
relative differences 5e-16 to 2e-15 on every block.

**Cost.** About `4d^2` evaluations of `phi`, the same count as the stencil (`2d` gradients of `2d` blocks).
Removes `_Kp`, `_Kp_by_finite_differences`, `gradient`, `_Kp_by_jax` (about 60 lines). The finite differences and
the jax autodiff are good **checks** of this definition (an identity, in the brief's terms) and would move to the
tests: `TestKp` (tsd:1315-1450) already compares the two routes and checks symmetry. The test
`test_the_route_of_Kp_is_read_off_the_arrays` (tsd:1355) would go, since there would be one route.

---

## 7. The docstrings

1,782 lines. Each public docstring opens with the definition **in words**, and it is right and complete:

- `mu` (sd:1190): "the left of bond `i`, in the `L` basis: the `L` cores of sites `0 .. i-1`, each over its `D` core
  and its input, from the ones at bond 0."
- `nu_tilde` (sd:2048-2051), `eta_D_tilde_dot` (sd:2558-2564), `Jp` (sd:2787-2792), `g` (sd:2852-2856), `Kp`
  (sd:3031-3040): likewise.

So a reader can stop at the first paragraph. None states an index formula (`mu[i]_b = sum ... prod ...`); the
words carry it, with the module docstring (sd:5-143) as the key to the words. The rest of each docstring is a
recurrence (22 functions state one; these are facts about the **engine**, not the definition) and examples that
check the recurrence. 45 examples each rebuild the same 3-site frame in about 10 lines (`>>> frame = (D, U, L, R)`
occurs 45 times), so about 450 lines are one setup repeated.

The code is a transcription of the words, one layer down: "the `L` cores of sites `0 .. i-1` over `D` and the
input" is `_left_side(S.L, S.D, S.inputs, i)`, which is `_subnetwork(tt, tucker, inputs, range(i), range(i),
_BOND[i])`. For the tilde variables the words "the seed takes the place of one of the inputs, summed" are
`_seeded` plus `_times`, a transcription a reader must decode.

---

## 8. Habits

1. **A harness around every definition.** `S = _setting(...)`, then the definition as a lambda or nested `*_at`
   passed to `_each(i, range(...), at, name)` (sd:1259, sd:1578-1582, sd:2614-2619). Guide: write the definition at
   one index as the function's body; return all indices with one plain `tuple(... for i in ...)` if that option is
   wanted.
2. **A sum over places held as a list of argument tuples.** `_frame_form`/`_raw_form` return `(tt, tucker)` lists,
   `_seeded` returns `(inputs, factor)` lists, consumed in comprehensions, with `_sum(terms, _zeros(S,
   _bond_size(...)))` for the empty case (sd:1579-1581, sd:2027-2029, sd:2615-2618). Guide: a sum over sites is a
   `for` loop with an accumulator in the definition.
3. **The kind hidden in helpers.** `_seeded` (sd:636), `_map_type_of_z` (sd:700), `_per_mode` (sd:401),
   `_dense_sample` (sd:669), `_pair` (sd:845-849), `_modes_of_data` (sd:713). Only `xi_tilde` and `xi_tilde_dot`
   show `if kind == 'probe'` in the body (sd:1957, sd:2384). Guide: where probe and apply differ mathematically,
   the `if` belongs in the definition.
4. **Jets threaded through every array.** The inputs and the seed are complex grid values (`S.inputs`, `seed_M`)
   and 37 call sites end in `_taylor`. Guide: a jet is a property of polynomials; lift once, outside the definition.
5. **Validation inside arithmetic.** `_weight_squared` validates both weights (sd:776, sd:782), `residual`
   validates `y` (sd:692), repeated per call. Guide: check structure once, at entry, then compute.
6. **Two routes for one quantity.** `Kp` by stencil or by jax (sd:953-959); jets by DFT here and by Cauchy product
   in `dense_probe`. Guide: a reference has one definition per quantity; other routes are tests.

## 9. Models

- `_leaf` (sd:533-539): `einsum('io,...o->...i', B, w)`, nothing else.
- `_tensor` (sd:542-557) and `_subnetwork` (sd:460-489): one einsum string built visibly, site by site, with the
  end vectors of ones written out. A reader learns the three letter tables (sd:438-440) once.
- `_left_side`, `_right_side`, `_trunk` (sd:492-530): each a one-line choice of sites for `_subnetwork`, named as
  the mathematics names them.
- `_jacobian_transpose` (sd:862-881): "apply the forward map to each unit direction, pair with the seed", in 8 lines.
- `_taylor`'s docstring (sd:362-370): a clean statement of why the DFT gives exact coefficients.

## 10. Deviations from a clean specification

- **One signature for 38 functions**, accepting and ignoring the arguments a variable does not read (sd:125;
  enforced at tsd:1573). `mu(..., y=anything)` is accepted. The domain of each function is not what its signature
  says.
- **Output type depends on arguments**: on `kind` (probe `z` is a tuple of `d` arrays, apply one array, sd:401-405)
  and on `i is None` (a tuple or one array, sd:387-391). The brief calls a string-dependent output type
  unacceptable; here it is what lets the tests loop over names.
- **Two definitions under one name**: `nu_L_dot`, `eta_D_dot` are the frame form or the raw form, chosen by which
  keyword is given, raw winning if both (`_either_form`, sd:621-624).
- **`Kp`'s blocks are named `V_tilde_dot`, `H_tilde_dot` but have the shapes of `D` and `L`** (sd:906-907,
  sd:3027-3028), the corewise coordinates, while `V_tilde`, `H_tilde` have the shapes of `V` and `H`.
- **Entries held two ways**: `z` and `r` of entries go through `dense_entries` (indexing, sd:677-678); every other
  output of entries goes through `dense_apply` at unit vectors (sd:671).
- **The sample is validated three times** on the deep paths: `_setting` (sd:287-316), then `dense_probe`'s
  `_require_per_mode` and `_dense_jet` (probing.py:436, 485-502).
- **A cap of 16 sites** from the einsum letter tables (sd:281, sd:438-440).

## 11. Not determined

- How much slower the jet cases of `tests/test_sampling_definitions.py` would run with a per-node loop (case 1);
  not measured. Keeping the grid as a batch axis, but inside `jet_coefficients` only, avoids the question.
- Whether anything outside the tests relies on the uniform signature (the doctests use `getattr` over names at
  sd:2443, sd:3314).
- Whether `Kp` by jax is valued as a check that the reference runs under jax autodiff; if so, it belongs in
  `tests/test_dispatch.py` style checks, not as a second route.
- I did not read the 2,245-line test file beyond its structure, the independence guard (tsd:1491-1560), the
  signature test (tsd:1573) and the `Kp` tests (tsd:1315-1450).
