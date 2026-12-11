# The sampling engine's graph, restated on site-indexed environments

_2026-12-11. The working document for whoever builds it. The maintainer's page is `GRAPH.html`; the check is
`check_graph.py` (section 8). Nothing in the library is changed. Governing decisions: `../SPEC.md` §1, §2, §5, §6 and
the session entries of 2026-12-09 and 2026-12-11 in `../../design_point_frame_tangent.md`. Where this document had to
choose something those leave open, it says so and the choice is in the questions of `GRAPH.html` (Q1 to Q5).
Revision 2, the same day: omission narrowed to missing cores (a zero start through an existing core is ordinary, as
today); the store name `G` settled by the maintainer._

Throughout: sites `i = 0 … d−1`; `left_ranks[i]`, `right_ranks[i]` are the left and right legs of the hole at site
`i` (SPEC §2); the boundary legs `left_ranks[0]` and `right_ranks[d−1]` may have any size. "Today" means
`t3toolbox/backend/sampling/sampling_variables.py` at commit `e2fd8d5d`.

## 1. The store bindings

A store is read **by site**: "the core of `X` at site `i`", written `X(i)`. Each store covers a range of sites.

| Kind of call | Store | Bound to | Entries | Sites covered: `X(i)` is |
|---|---|---|---|---|
| frame call | `D` | the frame's down cores | `d` | `D[i]`, `i = 0…d−1` |
| | `U` | the frame's up cores | `d` | `U[i]`, `i = 0…d−1` |
| | `L` | the frame's left cores | `d − 1` | `L[i]`, `i = 0…d−2`; none at `d−1` |
| | `R` | the frame's right cores | `d − 1` | `R[i−1]`, `i = 1…d−1`; none at `0` |
| | `Vc`, `Hc` | the centers (argument `centers=`) | `d` each | site `i` |
| | `V`, `H` | the coordinates (`variations=`) | `d` each | site `i` |
| | `D_dot`, `G_dot` | the raw direction (`core_directions=`), in the shapes of `D` and `G` | `d` each | site `i` |
| the base point as a T3, inside a frame call | `G` | `(L[0], …, L[d−2], Hc[d−1])`, made at entry when `centers` is given. The name is decided (the maintainer, 2026-12-11): the T3's own name for its TT cores | `d` | `G[i]`, `i = 0…d−1` |
| | `D` | as above (the T3's Tucker cores are the frame's `D`) | `d` | |
| a T3 call `(B, G)` | `D` | `B` | `d` | `B[i]` |
| | `G` | `G` | `d` | `G[i]` |
| | `D_dot`, `G_dot` | `core_directions=` | `d` each | |

What each sweep reads, as SPEC §5 decides it, follows from the coverage: a left sweep steps through sites `0…d−2`,
a right sweep through `d−1…1`, a site row reads sites `0…d−1`.

| Call | Left sweep reads | Right sweep reads | Site rows read |
|---|---|---|---|
| T3, TT cores `G` | `G(0…d−2)` | `G(1…d−1)` | `G(0…d−1)` |
| frame | `L(0…d−2)`: all of `L` | `R(1…d−1)`: all of `R` | `U`, `D`, coordinates; `L`, `R` where they cover |
| base point as a T3 | `L(0…d−2)`: the frame's own | `G(1…d−1)` = `L[1…d−2]`, `Hc[d−1]` | `G(0…d−1)` |

One consequence of the name: the raw direction's second element, `core_directions=(D_dot, L_dot)` today, is
`(D_dot, G_dot)`, in the same shapes (today's `L_dot[d−1]` already had the shape of `Hc[d−1]`).

**Where a step would read a core that does not exist.** Every store covers every site its rows step through, with
these exceptions only (searched over every row of the probe, apply and entries graphs):

| Row | Kinds | Where | The term omitted |
|---|---|---|---|
| `mu_R_dot` (left sweep over `R`) | all | its step at site 0 | the carry term `mu_term(mu_R_dot[0], R(0), xi[0])`: there is no `R(0)` |
| `_frame.nu_L_dot` (right sweep over `L`) | all | its step at site `d−1` | the carry term `nu_term(L(d−1), xi[d−1], nu_L_dot[d−1])`: no `L(d−1)` |
| `_frame.eta_D_dot` (site row) | all | sites 0 and `d−1` | `eta_term(mu_R_dot[0], R(0), nu[0])` at 0; `eta_term(mu[d−1], L(d−1), nu_L_dot[d−1])` at `d−1` |
| `Jp`, frame route (`close` row) | apply, entries | at `d = 1` only | the carry term through `R(d−1) = R(0)` |

In each case the omitted term's other chain factor is the end entry `mu_R_dot[0]` or `nu_L_dot[d−1]`, which is zero,
so omitting it is exact. Every other sweep from zero (the tilde, tilde-dot and raw dot chains, and the twins) steps
only through sites its store covers (`L(0…d−2)`, `R(1…d−1)`, `G(0…d−1)`) and keeps an ordinary zero start, multiplied
through an existing core as today.

Sizes are read off the boundary: on a frame call `left_ranks[i] = U[i].shape[-3]`, `right_ranks[i] = U[i].shape[-1]`
(SPEC §2: "Leg sizes are read off `U`"); on a T3 call the bond ranks `r[0…d]` off `G`.

## 2. The graph tables

Format of today's module docstring, with one column more: **Change** is one of *unchanged*, *reads changed*,
*definition changed* (same name, the value or index changes), *new*, *removed*. "Definition changed (index)" means the
recurrence is the same and only the index shifts or the end entry goes; "missing core" means a step would read a
store at a site the store does not cover, and the term that reads it is omitted (section 4.4). The
`Needs` column writes `cen` for `centers`, `var` for `variations`, `cor` for `core_directions`.

### 2.1 The probe kind, frame call (the manifold graph), in full

| Variable | Driver | Step | Reads | Needs | K | Start | Change |
|---|---|---|---|---|---|---|---|
| `xi` | site | `xi_step` | `D`, `w` | | no | | unchanged |
| `mu` | left | `mu_step` | `L`, `xi` | | no | ones | definition changed (index: `d` entries; the start's size is the left boundary leg) |
| `nu` | right | `nu_step` | `R`, `xi` | | no | ones | definition changed (index: new `nu[i]` = old `nu[i+1]`) |
| `nu_L` | right | `nu_step` | `G`, `xi` | cen | no | ones | reads changed (`L` → `G`); needs `centers`; definition changed (index) |
| `eta` | site | `eta_step` | `mu`, `U`, `nu` | | no | | unchanged (reads `nu[i]`, no offset; same value) |
| `eta_D` | site | `eta_step` | `mu`, `G`, `nu_L` | cen | no | | reads changed (`L` → `G`); needs `centers` |
| `z` | site | `z_step` | `eta`, `Vc` | cen | no | | needs changed (`Vc` → `centers`) |
| `z` | site | `z_step` | `eta_D`, `D` | `_corewise` | no | | needs changed: the T3 graph's route only (Q3) |
| `r` | whole | `r_step` | `z`, `y` | `y` | no | | unchanged |
| `f` | whole | `f_step` | `r`, `block_weight`, `full_weight` | | no | | unchanged |
| `r_block_sumsq` | whole | `r_block_sumsq_step` | `r`, `block_weight`, `full_weight` | | no | | unchanged |
| `w_tilde` | whole | `w_tilde_step` | `r`, `block_weight`, `full_weight` | | no | | unchanged |
| `xi_tilde` | site | `xi_tilde_step` | `D`, `w_tilde` | | no | | unchanged |
| `mu_tilde` | left | `mu_tilde_step` | `L`, `mu`, `xi`, `xi_tilde` | | no | zeros | definition changed (index) |
| `nu_tilde` | right | `nu_tilde_step` | `R`, `nu`, `xi`, `xi_tilde` | | no | zeros | definition changed (index) |
| `eta_tilde` | site | `eta_tilde_step` | `mu_tilde`, `mu`, `U`, `nu_tilde`, `nu` | | no | | unchanged |
| `_eta_tilde_top` | site | `eta_tilde_top_step` | `mu_tilde`, `mu`, `U`, `nu_tilde`, `nu`, `w` | | no | | unchanged |
| `nu_L_tilde` | right | `nu_tilde_step` | `G`, `nu_L`, `xi`, `xi_tilde` | cen | no | zeros | reads changed (`L` → `G`); definition changed (index) |
| `eta_D_tilde` | site | `eta_tilde_step` | `mu_tilde`, `mu`, `G`, `nu_L_tilde`, `nu_L` | cen | no | | reads changed (`L` → `G`) |
| `_eta_D_tilde_top` | site | `eta_tilde_top_step` | `mu_tilde`, `mu`, `G`, `nu_L_tilde`, `nu_L`, `w` | cen | no | | reads changed (`L` → `G`) |
| `V_tilde` | site | `V_tilde_step` | `_eta_D_tilde_top`, `eta_D`, `w`, `w_tilde` | `_corewise` | no | | unchanged |
| `V_tilde` | site | `V_tilde_step` | `_eta_tilde_top`, `eta`, `w`, `w_tilde` | | no | | unchanged |
| `H_tilde` | site | `H_tilde_step` | `mu_tilde`, `mu`, `xi_tilde`, `xi`, `nu_L_tilde`, `nu_L` | `_corewise` | no | | unchanged |
| `H_tilde` | site | `H_tilde_step` | `mu_tilde`, `mu`, `xi_tilde`, `xi`, `nu_tilde`, `nu` | | no | | unchanged |
| `g` | whole | `g_step` | `V_tilde`, `H_tilde` | | no | | unchanged |
| `xi_U_dot` | site | `xi_dot_step` | `V`, `w` | var | yes | | unchanged |
| `mu_R_dot` | left | `mu_dot_step` | `R`, `mu`, `xi`, `xi_U_dot`, `U`, `H` | var | yes | zeros | definition changed (missing core: its step at site 0 has no `R(0)`, so no carry term) |
| `_frame.nu_L_dot` | right | `nu_dot_step` | `L`, `nu`, `xi`, `xi_U_dot`, `U`, `H` | var | yes | zeros | definition changed (index; missing core: its step at site `d−1` has no `L(d−1)`, so no carry term) |
| `_frame.eta_D_dot` | site | `eta_dot_step` | `mu_R_dot`, `R`, `mu`, `H`, `L`, `_frame.nu_L_dot`, `nu` | var | yes | | definition changed (missing cores: no `R(0)` term at site 0, no `L(d−1)` term at site `d−1`) |
| `xi_dot` | site | `xi_dot_step` | `D_dot`, `w` | cor | yes | | unchanged |
| `mu_dot` | left | `mu_dot_step` | `L`, `mu`, `xi`, `xi_dot`, `L`, `G_dot` | cor | yes | zeros | reads changed (`L_dot` → `G_dot`) |
| `_raw.nu_L_dot` | right | `nu_dot_step` | `G`, `nu_L`, `xi`, `xi_dot`, `G`, `G_dot` | cor, cen | yes | zeros | reads changed (`L` → `G`); definition changed (index) |
| `_raw.eta_D_dot` | site | `eta_dot_step` | `mu_dot`, `G`, `mu`, `G_dot`, `G`, `_raw.nu_L_dot`, `nu_L` | cor, cen | yes | | reads changed (`L` → `G`) |
| `nu_L_dot` | whole | `identity_step` | `_raw.nu_L_dot` | cor | yes | | unchanged |
| `nu_L_dot` | whole | `identity_step` | `_frame.nu_L_dot` | var | yes | | unchanged |
| `eta_D_dot` | whole | `identity_step` | `_raw.eta_D_dot` | cor | yes | | unchanged |
| `eta_D_dot` | whole | `identity_step` | `_frame.eta_D_dot` | var | yes | | unchanged |
| `Jp` | site | `Jp_step` | `_frame.eta_D_dot`, `D`, `eta`, `V` | var | yes | | unchanged |
| `Jp` | site | `Jp_step` | `_raw.eta_D_dot`, `D`, `eta_D`, `D_dot` | cor | yes | | unchanged (reads; `centers` through `eta_D`) |
| `Jp_norm_sq` | whole | `Jp_norm_sq_step` | `Jp`, `block_weight`, `full_weight` | | yes | | unchanged |
| `xi_tilde_dot` | site | `xi_tilde_dot_step` | `D_dot`, `w_tilde` | cor | yes | | unchanged |
| `mu_tilde_dot` | left | `mu_tilde_dot_step` | `L`, `mu_dot`, `mu_tilde`, `mu`, `xi_tilde_dot`, `xi_dot`, `xi_tilde`, `xi`, `G_dot` | cor | yes | zeros | reads changed (`L_dot` → `G_dot`) |
| `nu_L_tilde_dot` | right | `nu_tilde_dot_step` | `G`, `_raw.nu_L_dot`, `nu_L_tilde`, `nu_L`, `xi_tilde_dot`, `xi_dot`, `xi_tilde`, `xi`, `G_dot` | cor, cen | yes | zeros | reads changed (`L` → `G`); definition changed (index) |
| `eta_D_tilde_dot` | site | `eta_tilde_dot_step` | `mu_tilde_dot`, `mu_dot`, `mu_tilde`, `mu`, `G`, `nu_L_tilde_dot`, `_raw.nu_L_dot`, `nu_L_tilde`, `nu_L`, `G_dot` | cor, cen | yes | | reads changed (`L` → `G`) |
| `_eta_D_tilde_dot_top` | site | `eta_tilde_dot_top_step` | as `eta_D_tilde_dot`, then `w` | cor, cen | yes | | reads changed (`L` → `G`) |
| `V_tilde_dot` | site | `V_tilde_dot_step` | `_eta_D_tilde_dot_top`, `_raw.eta_D_dot`, `w`, `w_tilde` | cor | yes | | unchanged |
| `H_tilde_dot` | site | `H_tilde_dot_step` | `mu_tilde_dot`, `mu_dot`, `mu_tilde`, `mu`, `xi_tilde_dot`, `xi_dot`, `xi_tilde`, `xi`, `nu_L_tilde_dot`, `_raw.nu_L_dot`, `nu_L_tilde`, `nu_L` | cor | yes | | unchanged |
| `Kp` | whole | `g_step` | `V_tilde_dot`, `H_tilde_dot` | cor | yes | | unchanged |
| `JtJp_seed` | whole | `w_tilde_step` | `Jp`, `block_weight`, `full_weight` | | yes | | unchanged |
| `_Jp.xi_tilde` | site | `xi_tilde_step` | `D`, `JtJp_seed` | | yes | | unchanged |
| `_Jp.mu_tilde` | left | `mu_tilde_step` | `L`, `mu`, `xi`, `_Jp.xi_tilde` | | yes | zeros | definition changed (index), as `mu_tilde` |
| `_Jp.nu_tilde` | right | `nu_tilde_step` | `R`, `nu`, `xi`, `_Jp.xi_tilde` | | yes | zeros | definition changed (index), as `nu_tilde` |
| `_Jp.eta_tilde_top` | site | `eta_tilde_top_step` | `_Jp.mu_tilde`, `mu`, `U`, `_Jp.nu_tilde`, `nu`, `w` | | yes | | unchanged |
| `_Jp.V_tilde` | site | `V_tilde_step` | `_Jp.eta_tilde_top`, `eta`, `w`, `JtJp_seed` | | yes | | unchanged |
| `_Jp.H_tilde` | site | `H_tilde_step` | `_Jp.mu_tilde`, `mu`, `_Jp.xi_tilde`, `xi`, `_Jp.nu_tilde`, `nu` | | yes | | unchanged |
| `JtJp` | whole | `g_step` | `_Jp.V_tilde`, `_Jp.H_tilde` | var | yes | | unchanged |
| `JtJp` | whole | `g_step` | `_Jp.V_tilde`, `_Jp.H_tilde` | `held:Jp` | yes | | unchanged |
| `JtJp` | whole | `g_step` | `_Jp.V_tilde`, `_Jp.H_tilde` | `held:JtJp_seed` | yes | | unchanged |

No row is new and none is removed. Every row stays, as decided ("nothing is removed because nothing calls it").
`centers` is declared on every row that reads `Vc`, `Hc` or `G` directly (11 rows of this table); every other row that needs the point gets
it through the closure, whose message names the chain (`'f' needs centers (needed through f -> r -> z)`).

### 2.2 The apply kind's own rows (the rest as probe's plain and dot blocks)

| Variable | Driver | Step | Reads | Needs | K | Start | Change |
|---|---|---|---|---|---|---|---|
| `z` | **close** | `mu_step` | `mu`, `G`, `xi` | cen | no | | definition changed: `z = Σ mu_term(mu[d−1], G(d−1), xi[d−1])`, `G(d−1) = Hc[d−1]` (today `close_step` of `mu[d]`); new driver (Q2) |
| `nu_tilde` | right | `nu_step` | `R`, `xi` | | no | w_tilde | definition changed (index) |
| `eta_tilde` | site | `eta_step` | `mu`, `U`, `nu_tilde` | | no | | unchanged |
| `_eta_tilde_top` | site | `eta_top_step` | `mu`, `U`, `nu_tilde`, `w` | | no | | unchanged |
| `nu_L_tilde` | right | `nu_step` | `G`, `xi` | cen | no | w_tilde | reads changed (`L` → `G`); definition changed (index) |
| `eta_D_tilde` | site | `eta_step` | `mu`, `G`, `nu_L_tilde` | cen | no | | reads changed (`L` → `G`) |
| `_eta_D_tilde_top` | site | `eta_top_step` | `mu`, `G`, `nu_L_tilde`, `w` | cen | no | | reads changed (`L` → `G`) |
| `V_tilde` | site | `V_top_step` | `_eta_D_tilde_top`, `w` | `_corewise` | no | | unchanged |
| `V_tilde` | site | `V_top_step` | `_eta_tilde_top`, `w` | | no | | unchanged |
| `H_tilde` | site | `H_readout_step` | `mu`, `xi`, `nu_L_tilde` | `_corewise` | no | | unchanged |
| `H_tilde` | site | `H_readout_step` | `mu`, `xi`, `nu_tilde` | | no | | unchanged |
| `g` | whole | `g_step` | `V_tilde`, `H_tilde` | | no | | unchanged |
| `Jp` | **close** | `mu_dot_step` | `mu_R_dot`, `R`, `mu`, `xi`, `xi_U_dot`, `U`, `H` | var | yes | | definition changed: the dot sweep's closing step at site `d−1` (reads `R(d−1) = R[d−2]`), summed; missing core at `d = 1` |
| `Jp` | **close** | `mu_dot_step` | `mu_dot`, `G`, `mu`, `xi`, `xi_dot`, `G`, `G_dot` | cor, cen | yes | | definition changed: the same, at the base point |
| `nu_L_tilde_dot` | right | `nu_dot_step` | `G`, `nu_L_tilde`, `xi`, `xi_dot`, `G`, `G_dot` | cor, cen | yes | zeros | reads changed (`L` → `G`); definition changed (index) |
| `eta_D_tilde_dot` | site | `eta_dot_step` | `mu_dot`, `G`, `mu`, `G_dot`, `G`, `nu_L_tilde_dot`, `nu_L_tilde` | cor, cen | yes | | reads changed (`L` → `G`) |
| `_eta_D_tilde_dot_top` | site | `eta_dot_top_step` | as `eta_D_tilde_dot`, then `w` | cor, cen | yes | | reads changed (`L` → `G`) |
| `V_tilde_dot` | site | `V_top_step` | `_eta_D_tilde_dot_top`, `w` | cor | yes | | unchanged |
| `H_tilde_dot` | site | `H_tilde_step` | `mu_dot`, `mu`, `xi_dot`, `xi`, `nu_L_tilde_dot`, `nu_L_tilde` | cor | yes | | unchanged |
| `Kp` | whole | `g_step` | `V_tilde_dot`, `H_tilde_dot` | cor | yes | | unchanged |
| `JtJp_seed` | whole | `w_tilde_step` | `Jp`, `block_weight`, `full_weight` | | yes | | unchanged |
| `_Jp.nu_tilde` | right | `nu_step` | `R`, `xi` | | yes | JtJp_seed | definition changed (index), as `nu_tilde` |
| `_Jp.eta_tilde_top` | site | `eta_top_step` | `mu`, `U`, `_Jp.nu_tilde`, `w` | | yes | | unchanged |
| `_Jp.V_tilde` | site | `V_top_step` | `_Jp.eta_tilde_top`, `w` | | yes | | unchanged |
| `_Jp.H_tilde` | site | `H_readout_step` | `mu`, `xi`, `_Jp.nu_tilde` | | yes | | unchanged |
| `JtJp` | whole | `g_step` | `_Jp.V_tilde`, `_Jp.H_tilde` | var / `held:Jp` / `held:JtJp_seed` | yes | | unchanged (three routes) |

`_ZERO_NAMES` is unchanged: `xi_tilde`, `mu_tilde`, `xi_tilde_dot`, `mu_tilde_dot` are still zero for apply and
entries (the seed sits on the right boundary leg, which no left side reaches).

### 2.3 What the entries kind changes

Nothing of its own. It is derived from apply's rows by the same table of steps (`xi_step` → `xi_gather_step`,
`xi_dot_step` → `xi_gather_step`, `V_top_step` → `V_scatter_step`; short nodes → full nodes). The two `close` rows read
no `w`, so the derivation passes them through. Checked: `z`, `g`, `Jp`, `JtJp`, `mu`, `nu` of entries against today
(section 8).

### 2.4 The T3 graph, derived

As today (`_corewise`): drop every row that reads `U`, `R`, `V`, `H`, `Vc`, `Hc` or a `_frame.*` node, then every
row that reads a dropped name; rename the survivors' names, reads, needs and starts by `_COREWISE_RENAME` (`nu_L` →
`nu`, `eta_D` → `eta`, and the rest of today's table); derive the twins. Three additions:

| Addition | Why |
|---|---|
| the store `L` is renamed `G` in the reads | a T3 has one TT store; its left sweeps read `G(0…d−2)` by the coverage rule, so `mu` is the same row on both calls |
| `centers` is removed from the needs | a T3 call is given its cores |
| the `z` route through `eta_D` needs `_corewise` | it is the T3 graph's `z` (Q3); on a frame call the `Vc` route is the only one |

The result, probe kind (the apply kind's is the same with apply's own rows):

| Variable | Driver | Reads | Start | Came from |
|---|---|---|---|---|
| `xi` | site | `D`, `w` | | `xi` |
| `mu` | left | `G`, `xi` | ones | `mu` (store `L` → `G`) |
| `nu` | right | `G`, `xi` | ones | `nu_L` |
| `eta` | site | `mu`, `G`, `nu` | | `eta_D` |
| `z` | site | `eta`, `D` | | `z` (`_corewise` route) |
| `r`, `f`, `r_block_sumsq`, `w_tilde`, `xi_tilde` | | as probe | | |
| `mu_tilde` | left | `G`, `mu`, `xi`, `xi_tilde` | zeros | `mu_tilde` |
| `nu_tilde` | right | `G`, `nu`, `xi`, `xi_tilde` | zeros | `nu_L_tilde` |
| `eta_tilde`, `_eta_tilde_top` | site | `mu_tilde`, `mu`, `G`, `nu_tilde`, `nu` (, `w`) | | `eta_D_tilde`, `_eta_D_tilde_top` |
| `V_tilde`, `H_tilde`, `g` | | the `_corewise` routes | | |
| `xi_dot`, `mu_dot`, `_raw.nu_dot`, `_raw.eta_dot`, `nu_dot`, `eta_dot`, `Jp` | | the raw rows with `G`, `G_dot` | | the raw rows |
| the tilde-dots, `V_tilde_dot`, `H_tilde_dot`, `Kp`, `JtJp_seed`, the twins, `JtJp` | | as on the frame | | |

Apply on a T3: `z` is the `close` row reading `mu`, `G`, `xi`: the same row as on a frame call, since it reads `G`.

## 3. The definitions, by site

Notation. `X(i)` is the core of store `X` at site `i` (section 1). `1_l`, `1_r` are the ones vectors of the left and
right boundary legs (sizes `left_ranks[0]`, `right_ranks[d−1]` on a frame; `r[0]`, `r[d]` on a T3); `0_l`, `0_r` the
zero vectors there. A sweep from zero starts from an ordinary zero vector, multiplied through existing cores as today.
The terms are today's: `mu_term(m, C, x) = 'Wa,aib,Wi->Wb'`, `nu_term(C, x, n) = 'aib,Wi,Wb->Wa'`,
`eta_term(m, C, n) = 'Wa,aib,Wb->Wi'`. A term that reads a core its store does not cover (`R(0)`, `L(d−1)`) is
omitted (section 4.4); it occurs only where marked "missing core".

```
FRAME CALL
xi[i]        = D[i] · w[i]
mu[0] = 1_l;    mu[i+1]  = mu_term(mu[i], L(i), xi[i])             i = 0..d-2
nu[d-1] = 1_r;  nu[i-1]  = nu_term(R(i), xi[i], nu[i])             i = d-1..1
eta[i]       = eta_term(mu[i], U[i], nu[i])
z[i]         = eta[i] · Vc[i]                                      (probe)
z            = Σ mu_term(mu[d-1], Hc[d-1], xi[d-1])                (apply, entries: the closing step)

mu_tilde[0] = 0_l;   mu_tilde[i+1] = mu_term(mu_tilde[i], L(i), xi[i]) + mu_term(mu[i], L(i), xi_tilde[i])
nu_tilde[d-1] = 0_r; nu_tilde[i-1] = nu_term(R(i), xi[i], nu_tilde[i]) + nu_term(R(i), xi_tilde[i], nu[i])
eta_tilde[i] = eta_term(mu_tilde[i], U[i], nu[i]) + eta_term(mu[i], U[i], nu_tilde[i])
apply: nu_tilde[d-1] = w_tilde · 1_r;  nu_tilde[i-1] = nu_term(R(i), xi[i], nu_tilde[i])

s[i] = mu_term(mu[i], H[i], xi[i]) + mu_term(mu[i], U[i], xi_U_dot[i])     the source of mu_R_dot at site i
t[i] = nu_term(H[i], xi[i], nu[i]) + nu_term(U[i], xi_U_dot[i], nu[i])     the source of nu_L_dot at site i
mu_R_dot[0] = 0_l   (an empty sum: no site left of site 0 to hold the direction)
mu_R_dot[i+1] = mu_term(mu_R_dot[i], R(i), xi[i]) + s[i]        missing core at i = 0: mu_R_dot[1] = s[0]
nu_L_dot[d-1] = 0_r (an empty sum)
nu_L_dot[i-1] = nu_term(L(i), xi[i], nu_L_dot[i]) + t[i]        missing core at i = d-1: nu_L_dot[d-2] = t[d-1]
eta_D_dot[i] = eta_term(mu_R_dot[i], R(i), nu[i])        sites 1..d-1   (missing core at 0)
             + eta_term(mu[i], H[i], nu[i])               every site
             + eta_term(mu[i], L(i), nu_L_dot[i])         sites 0..d-2   (missing core at d-1)
Jp[i] = eta_D_dot[i] · D[i] + eta[i] · V[i]                        (probe)
Jp    = Σ [ mu_term(mu_R_dot[d-1], R(d-1), xi[d-1]) + s[d-1] ]     (apply: the closing step; d = 1, missing core: Σ s[0])

THE BASE POINT AS A T3, INSIDE A FRAME CALL: G = (L[0], ..., L[d-2], Hc[d-1]); mu, mu_tilde are the frame's
nu_L[d-1] = 1_r;  nu_L[i-1] = nu_term(G[i], xi[i], nu_L[i])                     reads G(1..d-1)
eta_D[i]     = eta_term(mu[i], G[i], nu_L[i])
nu_L_tilde, eta_D_tilde: as nu_tilde, eta_tilde with G for R and U, nu_L for nu   (apply: from w_tilde · 1_r)
raw direction (D_dot, G_dot), xi_dot[i] = D_dot[i] · w[i]:
  a[i] = mu_term(mu[i], G_dot[i], xi[i]) + mu_term(mu[i], G[i], xi_dot[i])
  b[i] = nu_term(G_dot[i], xi[i], nu_L[i]) + nu_term(G[i], xi_dot[i], nu_L[i])
  mu_dot[0] = 0_l;      mu_dot[i+1]   = mu_term(mu_dot[i], L(i), xi[i]) + a[i]
  nu_L_dot[d-1] = 0_r;  nu_L_dot[i-1] = nu_term(G[i], xi[i], nu_L_dot[i]) + b[i]
  eta_D_dot[i] = eta_term(mu_dot[i], G[i], nu_L[i]) + eta_term(mu[i], G_dot[i], nu_L[i])
               + eta_term(mu[i], G[i], nu_L_dot[i])
  Jp[i] = eta_D_dot[i] · D[i] + eta_D[i] · D_dot[i]                 (probe, raw route)
  Jp    = Σ [ mu_term(mu_dot[d-1], G[d-1], xi[d-1]) + a[d-1] ]      (apply, raw route)
tilde-dot (probe): today's six terms per step, with the index shifted; starts 0_l, 0_r.
tilde-dot (apply): nu_L_tilde_dot = the nu_L_dot recurrence with nu_L_tilde for nu_L;
  eta_D_tilde_dot = the eta_D_dot formula with nu_L_tilde, nu_L_tilde_dot for nu_L, nu_L_dot.

T3 CALL (B, G): the base-point rows with D = B, the left sweeps over G(0..d-2), and the names of section 2.4.
```

### 3.1 Every chain variable: start, store, size of entry `i`, today's entry

| Variable (graph) | Start | Sweeps | Size of entry `i` | Equals today's |
|---|---|---|---|---|
| `mu` (both) | `1_l` | `L` / `G(0…d−2)` | `left_ranks[i]` (T3: `r[i]`) | `mu[i]`; today's `mu[d]` goes |
| `nu` (frame) | `1_r` | `R` | `right_ranks[i]` | `nu[i+1]`; today's `nu[0]` goes |
| `nu_L` (frame) / `nu` (T3) | `1_r` | `G(1…d−1)` | `left_ranks[i+1]` for `i < d−1`, `right_ranks[d−1]` at `d−1` (T3: `r[i+1]`) | `nu_L[i+1]` |
| `mu_tilde`, `_Jp.mu_tilde` (probe) | `0_l` | `L` | as `mu` | `mu_tilde[i]` |
| `nu_tilde`, `_Jp.nu_tilde` (probe frame) | `0_r` | `R` | as `nu` | `nu_tilde[i+1]` |
| `nu_tilde`, `_Jp.nu_tilde` (apply frame) | `w_tilde · 1_r` (`JtJp_seed · 1_r`) | `R` | as `nu` | `nu_tilde[i+1]` |
| `nu_L_tilde` (frame) / `nu_tilde` (T3), probe | `0_r` | `G(1…d−1)` | as `nu_L` | `nu_L_tilde[i+1]` |
| `nu_L_tilde` / `nu_tilde`, apply | `w_tilde · 1_r` | `G(1…d−1)` | as `nu_L` | `nu_L_tilde[i+1]` |
| `mu_R_dot` | `0_l` | `R` (sites 1…d−2 as the carry's core; missing core at site 0) | `right_ranks[i−1]` for `i ≥ 1`, `left_ranks[0]` at `0` | `mu_R_dot[i]` |
| `_frame.nu_L_dot` (public `nu_L_dot` with `variations`) | `0_r` | `L` (sites 1…d−2; missing core at site `d−1`) | as `nu_L` | `nu_L_dot[i+1]` |
| `mu_dot` (both) | `0_l` | `L` / `G(0…d−2)` | as `mu` | `mu_dot[i]` |
| `_raw.nu_L_dot` / `_raw.nu_dot` | `0_r` | `G(1…d−1)` | as `nu_L` | `nu_L_dot[i+1]` / `nu_dot[i+1]` |
| `mu_tilde_dot` (probe) | `0_l` | `L` / `G(0…d−2)` | as `mu` | `mu_tilde_dot[i]` |
| `nu_L_tilde_dot` / `nu_tilde_dot` | `0_r` | `G(1…d−1)` | as `nu_L` | `[i+1]` |

`mu_R_dot[0]` and the frame's `nu_L_dot[d−1]` stay as entries: each is an empty sum (the environment of an end site
holding a switched core beyond the end), the zero vector on the boundary leg, of size `left_ranks[0]` and
`right_ranks[d−1]`.

SPEC §5 says the chains have "sizes `left_ranks[i]` and `right_ranks[i]`". That holds for `mu` and `nu`, the chains in
their own basis. A chain in the other basis has the neighbouring site's size, and the boundary leg at its end
(`nu_L[i]`: `left_ranks[i+1]`, `right_ranks[d−1]` at the end; `mu_R_dot[i]`: `right_ranks[i−1]`, `left_ranks[0]` at 0).

The entries of today's chains that go are each a whole network contracted through a carrier (`mu[d]`, `nu[0]`,
`nu_L[0]`, the dot chains' last or first entry). The two that something read are restated as closing steps: apply's
`z` (today `Σ mu[d]`) and apply's `Jp` (today `Σ mu_R_dot[d]`, `Σ mu_dot[d]`).

A consequence for the docs: a cut at edge `e` (between sites `e` and `e + 1`) pairs `mu[e+1]` with `nu_L[e]` (or
`mu_R_dot[e+1]` with `nu[e]`). Today one index named the cut; now the left side of a cut is entry `e + 1` and the right
side entry `e`. The docs page's example ("pairing `mu[i]` and `nu_L[i]` at any bond") becomes the site contraction
`mu[i] · G[i] · xi[i] · nu_L[i]`, the same number at every site.

## 4. What the rule language and the drivers need

The `Rule` type is unchanged: `(name, step, reads, needs, carries_K, start)`. What changes is how a read is taken by
site, one new driver, and one rule for a core a store does not have. The `zeros` start keeps today's meaning.

### 4.1 Stores declare the sites they cover

A table beside `_STORES`: `L` covers `0…d−2` (index `i`), `R` covers `1…d−1` (index `i − 1`), every other store and
argument `0…d−1`. A driver takes "the core at site `i`" through it; a site the store does not cover gives no core,
and the term that would read it is omitted (4.4). The table replaces `_BOND_OFFSET`, `_at_sites` and the slicing that today trims nothing because every store
has `d` cores. (`ragged_scan` and `ragged_map` already raise on sequences of different lengths, commit `a1c11aac`, so a
driver that forgot the table fails loudly on ragged.)

### 4.2 Chain variables are indexed by site

`_SHAPES` index `'bond'` becomes `'site'`; `_count` is `d` for every indexed variable; a site row reads entry `i` of
every chain (no offset). The size column needs the four cases of 3.1. One way that keeps the table short: at entry
build two tuples of `d + 1` sizes, the `L`-basis bonds `(left_ranks[0…d−1], right_ranks[d−1])` and the `R`-basis bonds
`(left_ranks[0], right_ranks[0…d−1])` (on a T3 call both are `r[0…d]`); a left environment of site `i` has the size at
`i` of its basis, a right environment the size at `i + 1`. These are the engine's internal sizes, not public ranks.

### 4.3 The drivers

| Driver | Today | Restated |
|---|---|---|
| `site` | `xmap` over `d` sites, bond variables offset by letter | `xmap` over `d` sites, every operand at entry `i`. Only `_frame.eta_D_dot` meets a missing core (sites 0 and `d−1`, 4.4) |
| `left` | `d` steps through the store, start prepended: `d + 1` bonds | entry 0 is the start; the step at site `i` makes entry `i + 1`, `i = 0…d−2`: `d − 1` steps, `d` entries |
| `right` | mirror | entry `d − 1` is the start; the step at site `i` makes entry `i − 1`, `i = d−1…1` |
| `close` | none (today a `whole` row with `close_step` on `mu[d]`) | **new.** The row's first read is a left chain; the driver applies the row's step at site `d − 1` with entry `d − 1` of that chain as the carry and the other reads at site `d − 1`, then sums the right boundary leg (`close_step`). Used by apply's `z` and its two `Jp` routes (Q2) |
| `whole` | | unchanged |

The start's size is the boundary leg where the sweep starts, read off `U` (frame) or `G` (T3), never off the swept
store: `R` has no core at site 0, and at `d = 1` `L` and `R` are empty. Its stacks `[K] + C` come off the frame's `C`
and the call's `K`, not off `store[0]`.

### 4.4 A core the store does not have (Q1)

Decided: no entry is computed through a core the frame does not have. A zero start multiplied through a core that
exists is ordinary and stays as it is today. Section 1 lists every place a step would read a missing core: three rows
of every kind (`mu_R_dot` at site 0, `_frame.nu_L_dot` at site `d−1`, `_frame.eta_D_dot` at sites 0 and `d−1`) and,
for apply and entries, the frame route of `Jp` at `d = 1`. In each the omitted term's other chain factor is the zero
entry `mu_R_dot[0]` or `nu_L_dot[d−1]`, so the restatement is exact.

**(A), recommended.** A store declares the sites it covers (4.1). **A term of a step that reads a store at a site the
store does not cover is omitted.** Zero starts stay ordinary. The terms are omitted in `mu_dot_step`, `nu_dot_step`
and `eta_dot_step`; the steps are told which by the driver (on ragged, `None` for the missing core). What the drivers
do, for these rows only:

| Row | Ragged | Uniform |
|---|---|---|
| `mu_R_dot` | the step at site 0 gets `None` for `R(0)` | the step at site 0 runs on its own, without the carry term; the scan runs over sites `1…d−2` from its result; entry 0 is the zero start |
| `_frame.nu_L_dot` | the step at site `d−1` gets `None` for `L(d−1)` | mirror: site `d−1` on its own, the scan over `d−2…1` |
| `_frame.eta_D_dot` | sites 0 and `d−1` get `None` | three maps: site 0 without the `R` term, sites `1…d−2` whole, site `d−1` without the `L` term |
| `Jp`, frame route, apply and entries (`close`) | at `d = 1`, `None` for `R(0)` | the same, decided by the static `d` |

Every other row runs exactly as today: one map, one scan from its start.

**(B).** No omission rule; the graph states the missing cores by splitting rows into rows over their stores' own sites:

| Added row | Driver | Over sites | What it is |
|---|---|---|---|
| `_frame.s` | site | `0…d−1` | `s[i]`, the direction's source at site `i` (new step: the two source terms of `mu_dot_step`) |
| `_frame.t` | site | `0…d−1` | `t[i]` (new step: the two source terms of `nu_dot_step`) |
| `_frame.eta_D_dot.R` | site | `1…d−1` | `eta_term(mu_R_dot[i], R(i), nu[i])` (new step: `K` on the left chain) |
| `_frame.eta_D_dot.H` | site | `0…d−1` | `eta_term(mu[i], H[i], nu[i])` (new step: `K` on the core) |
| `_frame.eta_D_dot.L` | site | `0…d−2` | `eta_term(mu[i], L(i), nu_L_dot[i])` (`eta_step`) |

`_frame.eta_D_dot` becomes a `whole` row that adds the three by site (new step). `mu_R_dot` becomes a sweep whose
entry 1 is `_frame.s[0]` and whose steps (sites `1…d−2`) add `_frame.s[i]` to the carry through `R(i)` (new step), with
entry 0 the zero vector; `_frame.nu_L_dot` the mirror from `_frame.t[d−1]`. Apply's frame `Jp` at `d = 1` needs one
more route, or the form `Jp = Σ_i ⟨s[i], nu[i]⟩` (a site row and a sum, equal to the closing step, checked in
`../lanes/orch/check_engine_restated.py`). The language then needs three things it does not have: **a sweep that
starts from another variable's entry, at entry 1 (or `d−2`) rather than at the boundary**; site rows over a sub-range
of the sites; and a sum that joins variables over different site ranges. About 5 rows added, 2 rewritten, 5 to 6 new
steps.

**(C), not recommended.** The earlier broad rule: every zero start is absent and every term reading it omitted. It
reaches 24 rows of the probe frame graph and 6 more of apply's own (every tilde, tilde-dot and dot sweep and every site
row reading them) and 16 multi-term steps, and makes the uniform drivers split every such map and scan, for no change
in any value: a zero start through an existing core gives zero as today.

`check_graph.py` confirms that (A) and (C) give the same values (section 8).

### 4.5 Needs, and the derivations

- `centers` is a fact, present when `centers=` is given; every row that reads `Vc`, `Hc` or `G` declares it (2.1, 2.2). The
  T3 derivation removes it from the needs (2.4).
- The `G` store on a frame call is made at entry when `centers` is given: `L ⧺ (Hc[d−1],)` on ragged; on uniform
  `concat(L_sc, Hc_sc[d−1:])`, with `Hc_sc`'s right leg re-padded to the `L` width (section 6). This is SPEC §4's "the
  point's cores from (frame, centers)", one function per layer; the engine calls it.
- `_COREWISE_RENAME` gains no variable; the store rename `L → G` is applied to reads only (2.4).
- The entries derivation (`_entries`) and the twin derivation (`_jp_twins`, `_JP_PATHS`) are unchanged.
- `_COREWISE_DROP` gains `Hc`. `_ARGUMENTS` gains `Hc`, `G_dot` and loses `L_dot`. A T3 call given `centers=` raises,
  as `variations=` does today.

## 5. The steps (`sampling_steps.py`)

| Step | Change |
|---|---|
| `mu_dot_step`, `nu_dot_step` | the carry term is omitted when the carry's core is missing (`None`): `mu_R_dot` at site 0, the frame's `nu_L_dot` at `d−1`, apply's frame `Jp` at `d = 1` (Q1 (A)) |
| `eta_dot_step` | the `R` term is omitted at site 0 and the `L` term at `d−1`, on the frame form only (Q1 (A)) |
| every other multi-term step | unchanged |
| `close_step` | takes the one array the `close` driver made (the step at site `d − 1`) and sums its last axis; today it takes the chain and reads `bonds[-1]` |
| `start_ones`, `start_node` | no code change; the driver passes the boundary leg's size |
| `start_zeros` | unchanged |
| `mu_step`, `nu_step`, `eta_step`, `xi_step`, `z_step`, `Jp_step`, the readouts, gather, scatter, whole steps | docstrings only: the recurrences by site (`nu[i−1] = nu_term(R(i), xi[i], nu[i])`) |
| new | none under (A). Under Q2's alternative, two `close` steps are added instead of the driver; under Q1 (B), 5 to 6 steps |
| removed | none |

## 6. The uniform layout

**Masks by site** (SPEC §6): `left`, `right` have `d` rows; `down`, `up` `d`; the coordinates' masks are the frame's.

| Array | Masked by |
|---|---|
| `L_sc[e]` | `left[e]`, `down[e]`, `left[e+1]` |
| `R_sc[e]` | `right[e]`, `down[e+1]`, `right[e+1]` (today `down` is taken whole for `R`; it becomes the `hi` part) |
| `U_sc[i]`, `H[i]`, `Hc[i]` | `left[i]`, `up[i]` / `down[i]`, `right[i]` (whole families; today `lo`/`hi` of bond families) |
| `G[i]` (base point) and `G_dot[i]` | `left[i]`, `down[i]`, then `left[i+1]` for `i < d−1` and `right[d−1]` at `d−1` |
| `mu`, `mu_tilde`, `mu_dot`, `mu_tilde_dot` entry `i` | `left[i]` |
| `nu`, `nu_tilde` entry `i` | `right[i]` |
| `nu_L` family entry `i` | `left[i+1]` for `i < d−1`; `right[d−1]` at `d−1` |
| `mu_R_dot` entry `i` | `right[i−1]` for `i ≥ 1`; `left[0]` at `0` |
| blocks | as today, by the core they stand for: `H_tilde` like `H`, `H_tilde_dot` like `G` |

As in 4.2, two `(d + 1)`-row families built at entry (the `L` basis `(left[0…d−1], right[d−1])`, the `R` basis
`(left[0], right[0…d−1])`) give every row of this table as "row `i`" or "row `i + 1`". On a T3 call both are the T3's
own bond masks.

**Start vectors.** A left sweep starts from ones masked by `left[0]`, a right sweep from ones masked by `right[d−1]`,
for every chain, any number of real slots. Today the start mask is the end row of the swept store's family
(`_STORE_FAMILY`), which for `mu_R_dot` would be a row of `R` that no longer exists; `_STORE_FAMILY` goes.

**One real slot on the boundary.** Nothing in the engine assumes it today (searched: the starts are masked ones,
`close_step` sums every slot of a masked array). The lane's adapter would have (`M5_engine.md` §7, `Hc[d−1][..., :1]`);
it is not built.

**Widths (Q4).** The boundary entries of the mixed-basis chains sit in the other basis's padded width:
`mu_R_dot[0]` (size `left_ranks[0]`) in the `R` width, `nu_L[d−1]` and its family (size `right_ranks[d−1]`) in the
`L` width; and `G_sc[d−1] = Hc_sc[d−1]` must have its right leg in the `L` width for the `nu_L` scan's carry to keep
one shape. So a uniform frame's `L` width must hold the right boundary leg and its `R` width the left one. Today's
packer (`ufv_conversions.t3frame_to_ut3frame`) gets this for free, because its bond tuples include the carriers' end
legs; under site-indexed ranks it must take them in explicitly. A structural check on the host masks at entry.

**Drivers.** Under (A) only the rows of 4.4 split: `mu_R_dot`'s and the frame `nu_L_dot`'s first step runs outside
the scan, and `_frame.eta_D_dot` is three maps. Every other row is one map or one scan, as today. At `d = 1` the left
and right supercores have zero slices and every sweep has no step.

## 7. Public variables whose type changes, and `HeldVariables`

### 7.1 Frame call (all kinds)

| Variable | Entries today → restated | What index `i` means | Shape of entry `i` (after `P + W + [K] + C`) |
|---|---|---|---|
| `mu`, `mu_tilde`, `mu_dot`, `mu_tilde_dot` | `d + 1` → `d` | bond `i` → left environment of site `i` (same arrays) | `left_ranks[i]` (unchanged) |
| `nu`, `nu_tilde` | `d + 1` → `d` | bond `i` → right environment of site `i`: new `[i]` = old `[i+1]` | `right_ranks[i]` |
| `nu_L`, `nu_L_tilde`, `nu_L_dot`, `nu_L_tilde_dot` | `d + 1` → `d` | as `nu`: new `[i]` = old `[i+1]` | `left_ranks[i+1]`; `right_ranks[d−1]` at `d−1` |
| `mu_R_dot` | `d + 1` → `d` | as `mu` | `right_ranks[i−1]`; `left_ranks[0]` at `0` |
| (correction to SPEC §5) | | | `mu[i]`, `nu[i]` have sizes `left_ranks[i]`, `right_ranks[i]`; a chain in the other basis (`nu_L`, `mu_R_dot` and their grades) has the neighbouring site's size and the boundary leg at its end, as above |
| `z` (probe) | unchanged | | needs `centers` (today it also ran without `Vc`, through the carrier) |
| `z` (apply, entries) | unchanged | | needs `centers` (today none) |
| `H_tilde`, `JtJp`'s `H` blocks | unchanged | | `(left_ranks[i], nD[i], right_ranks[i])` (today written `rL_i, nD_i, rR_(i+1)`: same numbers) |
| `H_tilde_dot`, `Kp`'s `H` blocks | unchanged | | the shape of `G[i]` (today `L[i]`, whose last was the carrier: same numbers) |
| arguments | `Vc=` → `centers=(Vc, Hc)`; `core_directions=(D_dot, L_dot)` → `(D_dot, G_dot)`, same shapes; the frame's `L`, `R` have `d − 1` cores | | |

Every other public variable keeps its type. `computed_names`' doctest changes (its line search becomes `eta, f, mu,
nu, r, xi, z`, the `Vc` route), as the lane noted.

### 7.2 T3 call

| Variable | Entries | Index | Size |
|---|---|---|---|
| `mu`, `mu_tilde`, `mu_dot`, `mu_tilde_dot` | `d + 1` → `d` | left environment of site `i` | `r[i]` |
| `nu`, `nu_tilde`, `nu_dot`, `nu_tilde_dot` | `d + 1` → `d` | right environment of site `i`: new `[i]` = old `[i+1]` | `r[i+1]` |

### 7.3 `HeldVariables`

Thirteen fields go from `len=d+1` to `len=d`: `mu`, `nu`, `nu_L`, `mu_tilde`, `nu_tilde`, `nu_L_tilde`, `mu_R_dot`,
`mu_dot`, `nu_L_dot`, `mu_tilde_dot`, `nu_L_tilde_dot`, `nu_dot`, `nu_tilde_dot`. Their comments state sizes by site
(3.1). `H_tilde`, `H_tilde_dot`, `JtJp` comments are rewritten in site ranks (same numbers). No field is added or
removed. The class's
doctest is unaffected (it checks no shape).

## 8. The check

`check_graph.py` computes, in plain numpy from the recurrences of section 3, every chain variable and output listed below, and compares it with today's engine run through
`sampling_variables` on the same data with the carriers put back (`L_old = L ⧺ Hc[d−1]`, `R_old = Hc[0] ⧺ R`), entry
by entry under the mapping of 3.1. Inputs: random stores with no orthogonality, `d = 4` (also run at `d = 1` and
`d = 2`), `N = (5, 6, 7, 8)`, `nD = (2, 3, 4, 3)`, `nU = (3, 4, 2, 5)`, `left_ranks = (2, 3, 4, 5)`, `right_ranks =
(6, 4, 7, 3)`: both boundary legs above 1. Stacks `W = (3,)`, `K = (2,)`, `C = (2,)`. No jets (`order = ()`).

| Group | What was compared | Comparisons at `d = 4` | Worst relative difference |
|---|---|---|---|
| probe, frame | `xi`, `mu`, `nu`, `nu_L`, `eta`, `eta_D`, `z` (both routes), `r`, `f`, `w_tilde`, `xi_tilde`, `mu_tilde`, `nu_tilde`, `eta_tilde`, `nu_L_tilde`, `eta_D_tilde`, `V_tilde`, `H_tilde`; `xi_U_dot`, `mu_R_dot`, `nu_L_dot` and `eta_D_dot` (frame form), `Jp`, `Jp_norm_sq`, `JtJp_seed`, `JtJp` | 28 | 1.0e-15 |
| probe, base point as a T3 | `xi_dot`, `mu_dot`, `nu_L_dot`, `eta_D_dot` (raw), `Jp` (raw route), `xi_tilde_dot`, `mu_tilde_dot`, `nu_L_tilde_dot`, `eta_D_tilde_dot`, `V_tilde_dot`, `H_tilde_dot` | 11 | 6.6e-16 |
| apply, frame | `z` (closing step; and through `G[d−1]`), `r`, `mu`, `nu`, `nu_L`, `nu_tilde`, `nu_L_tilde`, `eta_tilde`, `eta_D_tilde`, `V_tilde`, `H_tilde`, `mu_R_dot`, `nu_L_dot`, `eta_D_dot` (frame), `Jp` (closing step), `JtJp` | 18 | 1.6e-15 |
| apply, base point as a T3 | `mu_dot`, `nu_L_dot`, `nu_L_tilde_dot`, `eta_D_dot`, `eta_D_tilde_dot`, `V_tilde_dot`, `H_tilde_dot`, `Jp` (raw closing step) | 8 | 9.4e-16 |
| entries, frame | `z`, `g`, `Jp`, `JtJp`, `mu`, `nu` (the apply recurrences at one-hot inputs, against today's entries kind) | 8 | 5.5e-16 |
| probe and apply, T3 with tails | `mu`, `z`, `nu`, `nu_tilde`, `nu_dot`, `nu_tilde_dot`, `eta`, `eta_tilde`, `xi_dot`, `eta_dot`, `eta_tilde_dot`, `mu_dot`, `g`, `Jp`, `Kp`; probe also `mu_tilde`, `mu_tilde_dot`, `xi_tilde_dot` | 37 | 9.4e-16 |
| dense anchors (no engine) | probe `z` (both routes) and `Jp` on a genuine frame and centers from `t3_orthogonal_representations`; apply `z`, `Jp` there; probe and apply `z`, `Jp` on a T3 with tails, against the dense tensor and the dense pushforward | 9 | 1.6e-14 |

All 119 comparisons agree to better than `2e-14` at `d = 4`, and to `3e-15` at `d = 1` and `d = 2`. At `d = 1` the
frame's `L` and `R` are empty and every sweep has no step.

The script runs in two modes, with the same results to the digit. By default it encodes the earlier broad rule (C):
every zero start is `None` and every term reading it dropped. With `--ordinary` it encodes (A): the tilde, tilde-dot
and raw dot chains (and the twins) start from ordinary zero vectors, multiplied through existing cores, and only a
missing core drops a term. Both: 119 comparisons, worst `1.6e-14` at `d = 4`, `3.0e-15` at `d = 1`, `3.1e-15` at
`d = 2`.

**Not compared:** jets (`order ≠ ()`; the restatement does not touch the jet algebra, but the short nodes
`_eta_tilde_top`, `_eta_D_tilde_top`, `_eta_D_tilde_dot_top` were checked only through `V_tilde`, `V_tilde_dot` at
`order = ()`, where they equal the full nodes); the uniform layout (masks, widths, the three-piece maps); weights other
than ones; held variables; `r_block_sumsq`; the entries kind's tilde-dots and `Kp` on a frame; `sum_over_samples=False`.
Today's `JtJp` on a T3 call was not compared (it was on a frame). The frame dense anchor uses boundary size 1 (the
orthogonal representations squash); the tailed cases are the random frame against today's engine and the T3 dense
anchors.

## 9. Unused entries ("junk indices")

The question: does any entry of any internal variable feed none of the engine's exterior outputs? Those outputs are
`z` (and with it `r`, `f`, `w_tilde`, `r_block_sumsq`), `g` and its blocks, `Jp` (and `Jp_norm_sq`), `JtJp` and its
seed, and `Kp` and its blocks. Today's `mu[d]` and `nu[0]` are the examples the redesign removes.

**Method** (`audit_junk.py`, run mechanically). The restated graph is written in plain numpy under Q1 option (A):
ordinary zero starts, and a term omitted only where its store has no core. Every entry `(variable, i)` of every chain
and site variable is tapped right after it is computed. For one entry at a time the tap adds random noise, everything
downstream is recomputed (inside a sweep the noise reaches the later entries), and the exterior outputs are compared
with the unperturbed run. Whether the closure computes the variable at all in that call is read off the engine's
closure for the call's outputs. The runs cover:
- kinds: probe, apply, entries;
- calls: a frame with `variations`, with `core_directions`, with both, and a T3 call with `core_directions`;
- `d = 4, 2, 1`, boundary legs 2 and 3.

The cross-check on today's graph uses today's engine. For each public chain and site variable the closure computes,
the variable is held through `HeldVariables` with one entry perturbed. A held variable is a leaf, so its own sweep is
not rerun. An entry therefore counts as unused only if it and every later entry of its chain change no output. The
route names `nu_L_dot` and `eta_D_dot` are skipped: the rows read the private nodes behind them.

### 9.1 The restated graph: entries the closure computes that change no output

| Kind | Call | `d = 4` | `d = 2` | `d = 1` |
|---|---|---|---|---|
| probe | frame, `variations` | `mu_R_dot[0]`, `nu_L_dot[3]` (frame form) | `mu_R_dot[0]`, `nu_L_dot[1]` | `mu_R_dot[0]`, `nu_L_dot[0]`; `xi[0]`, `xi_U_dot[0]` |
| probe | frame, `core_directions` | none | none | `xi[0]`, `xi_dot[0]` |
| probe | frame, both | `mu_R_dot[0]`, `nu_L_dot[3]` (frame form) | the same two | the same two; `xi[0]`, `xi_U_dot[0]`, `xi_dot[0]` |
| probe | T3 | none | none | `xi[0]`, `xi_dot[0]` |
| apply, entries | frame, `variations` or both | `mu_R_dot[0]` | `mu_R_dot[0]` | `mu_R_dot[0]` |
| apply, entries | frame, `core_directions` | none | none | none |
| apply, entries | T3 | none | none | none |

Sorted into the three cases asked for:

| Case | Entries | What it is |
|---|---|---|
| (i) unused wherever it is computed | `mu_R_dot[0]` (every kind, every frame call with `variations`); the frame form of `nu_L_dot[d−1]` (probe; apply and entries never compute the frame form) | the empty sums of section 3.1. Under (A) the only terms that would read them are the omitted missing-core terms |
| (ii) unused in some kinds or calls only | `xi[0]`, `xi_U_dot[0]`, `xi_dot[0]` at `d = 1`, probe kind only | with one mode, probe's `z` contracts no input. These leaves enter only terms whose other factor is a zero start (`mu_tilde[0]`, `nu_tilde[0]`, …), so they change nothing. The closure computes them (`H_tilde` reads `xi`; the dot sweeps read the leaves). Apply and entries use them (`z` closes through `xi[0]`). Today's graph has the same three (9.2): degenerate, not made by the restatement |
| (iii) a start that is read | `mu[0]`, `nu[d−1]`, `nu_L[d−1]` (ones); `mu_tilde[0]`, `nu_tilde[d−1]`, `nu_L_tilde[d−1]`, `mu_dot[0]`, the raw `nu_L_dot[d−1]`, `mu_tilde_dot[0]`, `nu_L_tilde_dot[d−1]`, `_Jp.mu_tilde[0]`, `_Jp.nu_tilde[d−1]`, and their T3 names (zeros, or the seed times ones) | read through existing cores in every call that computes them: not junk |

No other entry of any chain or site variable is unused, in any kind or call.

### 9.2 Cross-check: today's graph

| Kind | Call | Unused at `d = 4` (the same pattern at `d = 2`, `d = 1`) |
|---|---|---|
| probe | frame, `variations` | `mu[4]`, `mu_tilde[4]`, `mu_R_dot[4]`, `nu[0]`, `nu_tilde[0]` |
| probe | frame, `core_directions` | `mu[4]`, `mu_tilde[4]`, `mu_dot[4]`, `mu_tilde_dot[4]`, `nu[0]`, `nu_tilde[0]`, `nu_L[0]`, `nu_L_tilde[0]`, `nu_L_tilde_dot[0]` |
| probe | frame, both | the union of the two rows above |
| probe | T3 | `mu[4]`, `mu_tilde[4]`, `mu_dot[4]`, `mu_tilde_dot[4]`, `nu[0]`, `nu_tilde[0]`, `nu_tilde_dot[0]` |
| apply, entries | frame, `variations` | `nu_tilde[0]` |
| apply, entries | frame, `core_directions` | `nu_tilde[0]`, `nu_L_tilde[0]`, `nu_L_tilde_dot[0]` |
| apply, entries | frame, both | those three and `mu_dot[4]` (the `Jp` route is the frame's, so the raw closing entry is unread) |
| apply, entries | T3 | `nu_tilde[0]`, `nu_tilde_dot[0]` |
| probe, `d = 1` | every call | also `xi[0]` and the direction's leaf, as in 9.1 |

The method finds the known junk. `nu[0]` is unused wherever it is computed: every probe call, and on apply and entries
through its tilde, `nu_tilde[0]`; apply does not compute `nu`. `mu[d]` is unused on the probe kind, while apply reads
it as `z`. The same holds for every grade of both chains. Every one of these is an entry that the restatement removes.
`mu_R_dot[0]` is used today, but only because the carrier `R_old[0]` multiplies it.

### 9.3 What follows for `mu_R_dot[0]` and the frame's `nu_L_dot[d−1]`

Under (A) nothing reads them. The same is true under (B), and under (C), where they are "absent". They are unread
under any rule that computes nothing through a missing core. The choice is about the public type, and it is
independent of Q1:

| Option | `mu_R_dot`, frame `nu_L_dot` | For | Against |
|---|---|---|---|
| (a) keep `d` entries; the end entry is the empty sum, a zero vector on the boundary leg, never read | `d` entries, site-indexed like every chain | one rule for every chain (`d` entries, index = site); `nu_L_dot` has one type on both routes; no offset anywhere; the zero is a constant, computed through nothing | an entry no output depends on, kept for uniformity |
| (b) `d − 1` entries, the sites their store's sweep produces | `mu_R_dot`: sites `1…d−1`; frame `nu_L_dot`: sites `0…d−2`. Naturally indexed by edge, like `R` and `L` | no unread entry; matches the decided phrase "a dot sweep's first step is its source term alone" (the sweep has no start entry) | the public `nu_L_dot` has `d` entries on the raw route and `d − 1` on the frame route: one name, two types, unless the frame form gets a public name of its own (a new name, for the maintainer); site rows read `mu_R_dot` with an offset again; `HeldVariables` slots by route; empty at `d = 1` |

**Recommendation: (a).** The entry is a constant, so nothing is computed through a missing core. Keeping it costs one
zero vector and buys "every chain has `d` entries, indexed by site, on every route". Q1's recommendation, (A), stands.
With (b), (A) still works: the omitted carry term is the only reader of the start, so the start would not be stored.
(B) would make (b) the more natural choice, since its sweep starts from `s[0]` at entry 1.
