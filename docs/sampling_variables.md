# The sampling variables

Sampling a Tucker tensor train at input vectors (`entries`, `apply`, `probe`, their tangent forms and their
transposes) makes a family of intermediate arrays, the **sampling variables**. This page says what each one is
and how it is named. Every variable is the contraction of the part of the network on one side of an edge, and
its name says which side, in which basis, and what was put in.

The engine that computes them is
{py:func}`~t3toolbox.backend.sampling.sampling_variables.sampling_variables`; the dense definition of each, in a
function of the same name, is in {py:mod}`t3toolbox.backend.reference.sampling_definitions`.

## The network

A Tucker tensor train with `d` sites, numbered `0` to `d-1`, sampled at input vectors:

```
 bond 0     bond 1     bond 2            bond d
   |--[TT 0]--|--[TT 1]--|--  ...  --[TT d-1]--|          the TT cores
        |          |                     |                Tucker edge i, below TT core i
     [Tu 0]     [Tu 1]               [Tu d-1]             the Tucker cores
        |          |                     |                mode edge i, below Tucker core i
      w[0]       w[1]                 w[d-1]              the inputs
```

- **Bond `i`** is the edge to the left of site `i`, for `i = 0 .. d`. Bonds `0` and `d` are the two ends, each
  closed by a boundary vector (ones by default, so boundary ranks above 1 are allowed) or left open:
  [boundary data](#boundary-data).
- **Tucker edge `i`** joins TT core `i` to Tucker core `i`. **Mode edge `i`** joins Tucker core `i` to its input.

**A frame** `(D, U, L, R)` holds four stores of `d` cores each. At site `i`:

| Store | What it is | Legs, in order | Sizes |
| --- | --- | --- | --- |
| `D[i]` | the down Tucker core | Tucker edge, mode edge | `(nD_i, N_i)` |
| `L[i]` | the left TT core | bond `i`, Tucker edge, bond `i+1` | `(rL_i, nD_i, rL_(i+1))` |
| `R[i]` | the right TT core | bond `i`, Tucker edge, bond `i+1` | `(rR_i, nD_i, rR_(i+1))` |
| `U[i]` | the up TT core | bond `i`, Tucker edge, bond `i+1` | `(rL_i, nU_i, rR_(i+1))` |

- **The base point** is given beside the frame by its **centers** `centers = (Vc, Hc)`, in the shapes of a
  direction's `(V, H)`: each center alone in its hole of the frame is the base point. Its TT cores are
  `G = (L[0], ..., L[d-2], Hc[d-1])`, and the tensor is every `G[i]` over its `D[i]`. The right leg of
  `G[d-1] = Hc[d-1]` is bond `d` in the `R` basis, so `G`'s bond sizes `rG_i` are `rL_i` at bonds `0 .. d-1` and
  `rR_d` at bond `d`.
- **A direction in the frame's form** is `coordinates = (V, H)`. `V[i]`, of shape `(nU_i, N_i)`, sits under `U[i]`
  in place of `D[i]`. `H[i]`, of shape `(rL_i, nD_i, rR_(i+1))`, sits over `D[i]`, with `L` cores to its left and
  `R` cores to its right.
- **A direction in the raw form** is `core_directions = (D_dot, G_dot)`, with the shapes of `D` and `G`: the
  direction in which the base point's own cores move.

So each bond is written in two bases, the `L` basis (size `rL_i`) and the `R` basis (size `rR_i`), and each
Tucker edge in two, the `D` basis (size `nD_i`) and the `U` basis (size `nU_i`). The `L` and `D` bases are the
base point's own, except at bond `d`, where the base point is in `R`. The variables of the base point (`nu_L`,
`eta_D`, the raw dots, ...) need `centers`, and so do `z` and what is made from it (`r`, `f`, the seed, `g`, the
tilde variables); the frame's own (`mu`, `nu`, `eta`, the frame's dots, `Jp`, `JtJp`) do not.

## What identifies a variable

1. **The side that is contracted.** There are four, each with a letter.
2. **The basis the cut edge is written in**, named by a store: `L` or `R` for a bond, `D` or `U` for a Tucker
   edge.
3. **The grade: what was put into the subnetwork.** Nothing (plain); a direction at one site (dot); the seed in
   place of one input (tilde); both (tilde-dot).

| Letter | Side contracted | It travels | Usual basis | Other basis |
| --- | --- | --- | --- | --- |
| `mu` | the left of a bond: sites `0 .. i-1` | left to right | `L` | `R` |
| `nu` | the right of a bond: sites `i .. d-1` | right to left | `R` | `L` |
| `xi` | the leaf below a Tucker edge: Tucker core `i` on its input | bottom to top | `D` | `U` |
| `eta` | the trunk above a Tucker edge: everything except that leaf | top to bottom | `U` | `D` |

The usual basis of a letter is the store it travels away from.

**A name is `<letter>[_<basis>][_tilde][_dot]`**, with the index in brackets after it.

- The basis is written only where it is not the usual one: `nu_L`, `eta_D`, `mu_R`, `xi_U`.
- `_tilde` comes before `_dot`: `nu_L_tilde_dot`.
- `mu[i]` is what arrives at site `i` from the left, on bond `i`; `nu[i]` what arrives from the right, on bond
  `i+1`. `xi[i]` and `eta[i]` sit on Tucker edge `i`. All for `i = 0 .. d-1`.
- The letter under a tilde or a dot still says which side is contracted. It does not say which variable the
  tilde variable is the adjoint of; for that see [the multipliers](#the-multipliers).

In a formula the same name is written with the Greek letter, a tilde or a dot above it, and the basis and index
as subscripts. A mode edge has one basis, so `w`, `w_tilde`, `z` and `Jp` never carry one.

Four sides, two bases and four grades give 32 possibilities, of which 22 occur:

| Side contracted | In the base point's basis (`L`, `D`) | In the frame's other basis (`R`, `U`) |
| --- | --- | --- |
| The left of a bond | `mu`, `mu_dot`, `mu_tilde`, `mu_tilde_dot` | `mu_R_dot` |
| The right of a bond | `nu_L`, `nu_L_dot`, `nu_L_tilde`, `nu_L_tilde_dot` | `nu`, `nu_tilde` |
| The leaf below a Tucker edge | `xi`, `xi_dot`, `xi_tilde`, `xi_tilde_dot` | `xi_U_dot` |
| The trunk above a Tucker edge | `eta_D`, `eta_D_dot`, `eta_D_tilde`, `eta_D_tilde_dot` | `eta`, `eta_tilde` |

The first column is the base point's complete family: four sides in four grades. The second is what the
orthogonal frame adds. Beside these there are the input `w`, the seed `w_tilde`, and the
[outputs and blocks](#outputs-and-blocks).

### An example

```python
import numpy as np
import t3toolbox.backend.algebra.t3_constructors as t3_constructors
import t3toolbox.backend.algebra.fv_conversions as fv_conversions
import t3toolbox.backend.sampling.sampling_variables as sampling_variables
import t3toolbox.backend.reference.sampling_definitions as sampling_definitions

np.random.seed(0)
rng = np.random.default_rng(0)
shape, tucker_ranks, tt_ranks = (5, 6, 7), (2, 3, 2), (1, 2, 3, 1)
x = t3_constructors.t3_corewise_randn(shape, tucker_ranks, tt_ranks)
frame, centers = fv_conversions.t3_orthogonal_representations(x)  # (D, U, L, R) and (Vc, Hc)
ww = [rng.standard_normal((4, N)) for N in shape]                 # 4 samples: W = (4,)

# Ask the engine for variables by name.
mu, nu_L, eta_D, z = sampling_variables.sampling_variables('probe', frame, ww, ('mu', 'nu_L', 'eta_D', 'z'),
                                                           centers=centers)
print([m.shape for m in mu])        # one per site:               W + (rL_i,)
print([e.shape for e in eta_D])     # one per Tucker edge:        W + (nD_i,)
print([zi.shape for zi in z])       # one per mode:               W + (N_i,)

# The dense reference has a function of the same name for every variable.
print(np.allclose(mu[2], sampling_definitions.mu('probe', frame, ww, 2)))
print(np.allclose(eta_D[1], sampling_definitions.eta_D('probe', frame, ww, 1, centers=centers)))

# mu[i] is the left of bond i and nu_L[i-1] the right of it, both in the L basis at the bonds between two
# sites, so pairing them there closes the whole network: the same number at every such bond.
print(np.round([np.sum(mu[i] * nu_L[i - 1], axis=-1)[0] for i in (1, 2)], 6))
```

```
[(4, 1), (4, 2), (4, 3)]
[(4, 2), (4, 3), (4, 2)]
[(4, 5), (4, 6), (4, 7)]
True
True
[-5.432297 -5.432297]
```

## The seven terms

Every contraction is one of seven terms. Without jets each is one contraction; with [jets](#jets) it is the
same contraction with the jet axes multiplying as truncated polynomials.

| Term | Contraction | What it makes |
| --- | --- | --- |
| `xi_term(B, w)` | `'io,Wo->Wi'` | a leaf: a Tucker core applied to an input |
| `mu_term(mu, G, xi)` | `'Wa,aib,Wi->Wb'` | the left of the next bond |
| `nu_term(G, xi, nu)` | `'aib,Wi,Wb->Wa'` | the right of the previous bond |
| `eta_term(mu, G, nu)` | `'Wa,aib,Wb->Wi'` | a trunk |
| `z_term(eta, B)` | `'Wi,io->Wo'` | an output: a trunk through a Tucker core |
| `V_term(eta, w)` | `'Wi,Wo->io'` | a block with the legs of a Tucker core |
| `H_term(mu, xi, nu)` | `'Wa,Wi,Wb->aib'` | a block with the legs of a TT core |

`B` stands for any Tucker core and `G` for any TT core. A TT core has the legs `a` (its left bond), `i` (its
Tucker edge) and `b` (its right bond); a Tucker core has the legs `i` and `o` (its mode edge).

## The definitions

Each variable is given twice: by its recurrence, and as a subnetwork. The tables are for the `probe` kind;
[the three kinds](#the-three-kinds) says what changes for `apply` and `entries`.

One step of a recurrence is a function of {py:mod}`t3toolbox.backend.sampling.sampling_steps`, named by letter
and grade only. It serves both bases: `nu_step` given `R` cores makes `nu`, and given `L` cores makes `nu_L`.

### Plain

| Variable | Recurrence | As a subnetwork |
| --- | --- | --- |
| `xi[i]` | `xi_term(D[i], w[i])` | `D[i]` applied to the input `w[i]` |
| `mu[i+1]` | `mu_term(mu[i], L[i], xi[i])`, from `mu[0] = b_left` | the `L` cores of sites `0 .. i`, each over its `D` core and its input |
| `nu[i-1]` | `nu_term(R[i], xi[i], nu[i])`, from `nu[d-1] = b_right` | the `R` cores of sites `i .. d-1`, each over its `D` core and its input |
| `nu_L[i-1]` | `nu_term(G[i], xi[i], nu_L[i])`, from `nu_L[d-1] = b_right` | the same with the base point's `G` cores in place of `R` |
| `eta[i]` | `eta_term(mu[i], U[i], nu[i])` | `U[i]` with `mu[i]` on its left bond and `nu[i]` on its right: `L` cores to the left, `R` cores to the right, the leaf of site `i` left out |
| `eta_D[i]` | `eta_term(mu[i], G[i], nu_L[i])` | the same with `G[i]` in place of `U[i]` and `G` cores to the right: every TT core is a `G` core |

The start values `b_left` and `b_right` are the boundary vectors of the two end bonds: ones by default
([boundary data](#boundary-data)).

### Dot: a direction put in at one site

A dotted variable is a sum of terms. In each term the direction sits at one site of the contracted side, and
the sum is over that site.

**The frame's form, `coordinates = (V, H)`.** At its site the direction is `H` over the `D` core, or `U` over `V`
in place of the `D` core. The TT cores to its left are `L` cores and those to its right are `R` cores.

| Variable | Recurrence | As a subnetwork |
| --- | --- | --- |
| `xi_U_dot[i]` | `xi_term(V[i], w[i])` | `V[i]` applied to the input `w[i]` |
| `mu_R_dot[i+1]` | `mu_term(mu_R_dot[i], R[i], xi[i]) + mu_term(mu[i], H[i], xi[i]) + mu_term(mu[i], U[i], xi_U_dot[i])`, from `0` | the left of bond `i+1` with the direction at one of the sites `0 .. i` |
| `nu_L_dot[i-1]` | `nu_term(L[i], xi[i], nu_L_dot[i]) + nu_term(H[i], xi[i], nu[i]) + nu_term(U[i], xi_U_dot[i], nu[i])`, from `0` | the right of bond `i` with the direction at one of the sites `i .. d-1` |
| `eta_D_dot[i]` | `eta_term(mu_R_dot[i], R[i], nu[i]) + eta_term(mu[i], H[i], nu[i]) + eta_term(mu[i], L[i], nu_L_dot[i])` | the trunk above Tucker edge `i` with the direction at one site; at site `i` itself it can only be `H[i]` |

A bond to the right of the direction is in the `R` basis, because the cores after the direction are `R` cores,
and a bond to its left is in the `L` basis. So the left of a bond that contains the direction ends in the `R`
basis (`mu_R_dot`), and the right of a bond that contains it begins in the `L` basis (`nu_L_dot`).

**The raw form, `core_directions = (D_dot, G_dot)`.** At its site the direction is `G_dot` over the `D` core, or
`G` over `D_dot` in place of the `D` core. Every other TT core is a `G` core.

| Variable | Recurrence | As a subnetwork |
| --- | --- | --- |
| `xi_dot[i]` | `xi_term(D_dot[i], w[i])` | `D_dot[i]` applied to the input `w[i]` |
| `mu_dot[i+1]` | `mu_term(mu_dot[i], G[i], xi[i]) + mu_term(mu[i], G_dot[i], xi[i]) + mu_term(mu[i], G[i], xi_dot[i])`, from `0` | the left of bond `i+1` with the direction at one of the sites `0 .. i` |
| `nu_L_dot[i-1]` | `nu_term(G[i], xi[i], nu_L_dot[i]) + nu_term(G_dot[i], xi[i], nu_L[i]) + nu_term(G[i], xi_dot[i], nu_L[i])`, from `0` | the right of bond `i` with the direction at one of the sites `i .. d-1` |
| `eta_D_dot[i]` | `eta_term(mu_dot[i], G[i], nu_L[i]) + eta_term(mu[i], G_dot[i], nu_L[i]) + eta_term(mu[i], G[i], nu_L_dot[i])` | the trunk above Tucker edge `i` with the direction at one site; at site `i` itself it can only be `G_dot[i]` |

`nu_L_dot` and `eta_D_dot` appear in both tables: one name, one meaning, computed from whichever form of the
direction the call was given. The other four are one side in two bases: `mu_dot` and `mu_R_dot` are the left of
a bond with the direction in it, in the `L` and in the `R` basis; `xi_dot` and `xi_U_dot` are the leaf with the
direction in it, in the `D` and in the `U` basis.

### Tilde: the seed put in

**The seed** `w_tilde` is a vector of the data space, one array per output, stored with its jet axes flipped
(see [jets](#jets)). In a fit it is made from the residual `r = z - y` by the data metric:
`w_tilde = flip(block_weight² · full_weight² · r)`.

A tilde variable is its plain variable with the seed in place of one input, summed over which input. There is
one `mu_tilde`, one `nu_tilde`, one `xi_tilde` and one `eta_tilde`: one array per bond or site, as for the plain
variables.

| Variable | Recurrence | As a subnetwork |
| --- | --- | --- |
| `xi_tilde[i]` | `xi_term(D[i], w_tilde[i])` | `D[i]` applied to the seed `w_tilde[i]` |
| `mu_tilde[i+1]` | `mu_term(mu_tilde[i], L[i], xi[i]) + mu_term(mu[i], L[i], xi_tilde[i])`, from `0` | `mu[i+1]` with the seed in place of one of the inputs `0 .. i` |
| `nu_tilde[i-1]` | `nu_term(R[i], xi[i], nu_tilde[i]) + nu_term(R[i], xi_tilde[i], nu[i])`, from `0` | `nu[i]` with the seed in place of one of the inputs `i .. d-1` |
| `nu_L_tilde[i]` | the same through `L`, with `nu_L` | `nu_L[i]` with the seed in place of one of the inputs `i .. d-1` |
| `eta_tilde[i]` | `eta_term(mu_tilde[i], U[i], nu[i]) + eta_term(mu[i], U[i], nu_tilde[i])` | `eta[i]` with the seed in place of one input other than input `i` |
| `eta_D_tilde[i]` | `eta_term(mu_tilde[i], L[i], nu_L[i]) + eta_term(mu[i], L[i], nu_L_tilde[i])` | `eta_D[i]` with the seed in place of one input other than input `i` |

The tilde names always mean the seed made from the residual.

### Tilde-dot: both

At the base point, with the raw form of the direction. Each term has the direction at one site and the seed in
place of one input, and the sum is over both. The two may be at the same site.

| Variable | Recurrence | As a subnetwork |
| --- | --- | --- |
| `xi_tilde_dot[i]` | `xi_term(D_dot[i], w_tilde[i])` | `D_dot[i]` applied to the seed `w_tilde[i]` |
| `mu_tilde_dot[i+1]` | six terms: `mu_term` of `(mu_tilde_dot, G, xi)`, `(mu_dot, G, xi_tilde)`, `(mu_tilde, G, xi_dot)`, `(mu, G, xi_tilde_dot)`, `(mu_tilde, G_dot, xi)`, `(mu, G_dot, xi_tilde)` at site `i` | the left of bond `i+1` with the direction at one of the sites `0 .. i` and the seed in place of one of the inputs `0 .. i` |
| `nu_L_tilde_dot[i-1]` | the six mirror terms with `nu_term` and `nu_L` | the right of bond `i`, likewise |
| `eta_D_tilde_dot[i]` | six terms: `eta_term` of `(mu_tilde_dot, G, nu_L)`, `(mu_dot, G, nu_L_tilde)`, `(mu_tilde, G, nu_L_dot)`, `(mu, G, nu_L_tilde_dot)`, `(mu_tilde, G_dot, nu_L)`, `(mu, G_dot, nu_L_tilde)` | the trunk above Tucker edge `i` with the direction at one site and the seed in place of one input other than input `i` |

A tilde-dot variable is the derivative of its tilde variable along the raw direction, with the seed held.

## Outputs and blocks

| Name | Definition | What it is |
| --- | --- | --- |
| `z[i]` | probe: `z_term(eta[i], Vc[i])`; apply and entries: `mu_term(mu[d-1], Hc[d-1], xi[d-1])` closed with the ones of bond `d` | the value: the whole network at the base point (probe: with mode edge `i` open). On a corewise point, probe `z_term(eta[i], B[i])` |
| `r` | `z - y` | the residual |
| `f` | `½ <r, M r>` | the misfit, with `M = block_weight² · full_weight²` the data metric |
| `r_block_norm_sq` | the same sum, per block | |
| `y_norm_sq` | `<y, M y>` | the data's own sum: `2 f` at the zero tensor. A `y` shared by the stack counts once per base point |
| `y_block_norm_sq` | the same sum, per block | `r_block_norm_sq` at the zero tensor |
| `Jp[i]` | `z_term(eta_D_dot[i], D[i]) + z_term(eta[i], V[i])` in the frame's form; `z_term(eta_D_dot[i], D[i]) + z_term(eta_D[i], D_dot[i])` in the raw form | the derivative of `z` along the direction: the whole network with the direction at one site and mode edge `i` open |
| `Jp_norm_sq` | `<Jp, M Jp>` | |
| `V_tilde[i]` | corner coefficient of `V_term(eta_tilde[i], w[i]) + V_term(eta[i], w_tilde[i])` | a block with the shape of `V[i]`: the whole network with the leaf core under `U[i]` taken out, and the seed in place of one input, which may be input `i` |
| `H_tilde[i]` | corner coefficient of `H_term(mu_tilde[i], xi[i], nu[i]) + H_term(mu[i], xi_tilde[i], nu[i]) + H_term(mu[i], xi[i], nu_tilde[i])` | a block with the shape of `H[i]`: the whole network with the TT core of site `i` taken out, and the seed in place of one input |
| `g` | `(V_tilde, H_tilde)` | the gradient of `f` with respect to the frame's coordinate cores, before any gauge projection |
| `V_tilde_dot[i]` | corner coefficient of `V_term(eta_D_tilde_dot[i], w[i]) + V_term(eta_D_dot[i], w_tilde[i])` | a block with the shape of `D[i]`: the network at the base point with `D[i]` taken out, the direction at one site and the seed in place of one input |
| `H_tilde_dot[i]` | corner coefficient of nine `H_term`s of `mu[i]`, `xi[i]`, `nu_L[i]`: the tilde on one of the three and the dot on one of the three | a block with the shape of `G[i]`: the network at the base point with `G[i]` taken out, the direction at one site and the seed in place of one input |
| `Kp` | `(V_tilde_dot, H_tilde_dot)` | the second derivative of `<seed, z>` in the base point's cores, applied to `core_directions`: the curvature part of the exact Hessian |
| `JtJp_seed` | `flip(block_weight² · full_weight² · Jp)` | the seed made from `Jp` in place of `r` |
| `JtJp` | the blocks `(V_tilde, H_tilde)` computed from `JtJp_seed` | the Gauss-Newton product, before any gauge projection |

A block is summed over the samples (unless the call says `sum_over_samples=False`) and has no jet axes: the
**corner coefficient** is the coefficient of `s_1^n_1 ... s_m^n_m` of the product, which is how a flipped seed
pairs with a jet.

## The multipliers

A tilde variable is the multiplier of the dot of the *other* side of its edge, in the same basis.

| Tilde variable | Is the multiplier of | The edge, and its basis | Holds for |
| --- | --- | --- | --- |
| `nu_tilde` | `mu_R_dot` | a bond, `R` | every kind |
| `eta_tilde` | `xi_U_dot` | a Tucker edge, `U` | every kind |
| `mu_tilde` | `nu_L_dot` | a bond, `L` | `probe` only |
| `xi_tilde` | `eta_D_dot` | a Tucker edge, `D` | `probe` only |

The same statement for the direction: at a cut bond, the direction's sampled network is `mu_R_dot` paired with
`nu` (the direction is on the left) plus `mu` paired with `nu_L_dot` (the direction is on the right). At a cut
Tucker edge it is `xi_U_dot` paired with `eta` plus `xi` paired with `eta_D_dot`.

## The three kinds

The kinds differ in their inputs and outputs.

| Kind | Inputs | Output `z` |
| --- | --- | --- |
| `'probe'` | vectors `ww`, one array per mode | one array per mode, `z[i]`, with mode edge `i` left open |
| `'apply'` | vectors `ww` | one number per sample: every mode edge closed |
| `'entries'` | integer grid points `index`, one integer array per mode; the inputs are the unit vectors at `index` | one number per sample; no jets |

For `apply` and `entries` the seed is one number per sample and multiplies the boundary vector that closes bond
`d`. A side that reaches bond `d` (a right side, a trunk) has the seed as a factor: its tilde variable is the
seed times the plain one (`nu_tilde`, `nu_L_tilde`, `eta_tilde`, `eta_D_tilde`), and its tilde-dot variable the
seed times the raw dot (`nu_L_tilde_dot`, `eta_D_tilde_dot`). A side that does not reach bond `d` (a left side, a
leaf) has no place for the seed, so `xi_tilde`, `mu_tilde`, `xi_tilde_dot` and `mu_tilde_dot` are zero there.
They are not names of those kinds: asking for one raises, and the message says why.

## Boundary data

A chain is a segment in an environment. What the rest of a network contributes at an end bond is a **message**, the
arguments `incoming_left=` and `incoming_right=`. It is one polynomial, in `e1`, which moves the cores along the direction,
and `e2`, which moves the inputs along the seed, with `e1² = e2² = 0`; and it is given as a `BoundaryMessage`, whose fields
are its coefficients, `None` where one is zero:

| Field | The coefficient of | At the left | Its leg at a frame | At the right | Its leg at a frame | Shape |
| --- | --- | --- | --- | --- | --- | --- |
| `plain` | `1` | `mu` | `rL_0` | `nu` | `rR_d` | `F + W + C + (r,)` |
| `dot` | `e1` | `mu_dot` | `rR_0` | `nu_dot` | `rL_d` | `F + W + K + C + (r,)` |
| `tilde` | `e2` | `mu_tilde` | `rL_0` | `nu_tilde` | `rR_d` | `F + W + C + (r,)`, for `JtJp` with `K` before `C` |
| `tilde_dot` | `e1 e2`, on a corewise point | `mu_tilde_dot` | `r_0` | `nu_tilde_dot` | `r_d` | `F + W + K + C + (r,)` |

The shorter forms: one vector, `(r,)` or one per sample and base point `W + C + (r,)`, is the message that does not move;
`'ones'` (the default) is the vector of ones; `'open'` leaves the leg open. Every chain starts from the coefficient of its own
grade: `mu[0]` is the plain part of `incoming_left`, `mu_dot[0]` its dot part, `nu[d-1]` the plain part of `incoming_right`,
and so on. On the uniform layout the size `r` of a leg is its width. For
`apply` and `entries` the seed is one array, which every piece is given. It multiplies what arrives at bond `d`,
so `nu_tilde` starts from the seed times `nu`, and no tilde part is read.

**When the leg at the other end is open**, a part may differ from slot to slot of that leg. It then has an axis for the
slots, of the leg's size `r_open`, right after the samples: `F + W + (r_open,) + C + (r,)`, or
`F + W + (r_open,) + K + C + (r,)` where the table has `K`. A part in the shape of the table is the same for every slot.
Of what one neighbour sends, the tilde and the tilde-dot part differ, since its seed has an axis for the leg; its plain
and dot parts do not reach the leg. Asked with the slots of the leg as one more sample axis, the last one, the neighbour
sends all its parts in this shape ([an example](boundary_legs.md#pieces-that-exchange-messages)).

What each quantity reads, at each end:

| | `probe` | `apply`, `entries` |
| --- | --- | --- |
| `z` | plain | plain |
| `Jp` | plain, dot | plain, dot |
| `g`, and a transpose | plain, tilde | plain |
| `JtJp` | plain, dot, tilde | plain, dot |
| `Kp` | all four | plain, dot |

The other parts pass unread.

**What a piece sends** is asked for by name, `'outgoing_right'` at bond `d` and `'outgoing_left'` at bond 0, in the form of an
incoming message: one piece's `outgoing_right` is the next one's `incoming_left`. It has the parts that move in the call, `None`
for the others. [Boundary legs](boundary_legs.md#pieces-that-exchange-messages) shows two pieces that reproduce the whole.

**An open leg** is an axis of each variable that carries it, after the stacks: the left leg before the variable's
own axes, the right one after (`P + W + [K] + C + (r0, size, rd)`, each leg only where open). A value carries both;
otherwise the letter says which ends the variable's network reaches, a plain or dot variable carries those, and a
tilde variable the others, since its seed carries both legs and an end its network reaches contracts one:

| Variables | Legs they carry |
| --- | --- |
| `z`, `r`, `w_tilde`, `Jp`, `JtJp_seed` | both |
| `mu`, `mu_R_dot`, `mu_dot` | left |
| `nu`, `nu_L`, `nu_L_dot` | right |
| `eta`, `eta_D`, `eta_D_dot` | both |
| `xi`, `xi_U_dot`, `xi_dot` | neither |
| `mu_tilde`, `mu_tilde_dot` | right |
| `nu_tilde`, `nu_L_tilde`, `nu_L_tilde_dot` | left |
| `eta_tilde`, `eta_D_tilde`, `eta_D_tilde_dot` | neither |
| `xi_tilde`, `xi_tilde_dot` | both |
| the blocks `V_tilde`, `H_tilde`, `V_tilde_dot`, `H_tilde_dot`, `g`, `JtJp`, `Kp`; `f`, `r_block_norm_sq`, `Jp_norm_sq`, `y_norm_sq`, `y_block_norm_sq` | neither: they contract the legs |

The data `y`, a full weight and a held value carry them as `z` does. With a leg open the engine holds only values and
sums. A held variable depends on the boundary data it was computed with.

## On jax a call is one compiled program

A call on jax arrays is compiled as a whole the first time, and a later call of the same kind runs that program. It is compiled
again for other shapes or dtypes, another `want`, `order` or set of held names, and other settings. On the uniform layout the engine takes the
supercores alone, with every slot real: a caller that has masks masks for it. So a change of ranks at the same padded widths runs the same program.

`compiled=False` runs the call operation by operation instead. Each operation is then a small program of its own, which jax keeps, so
sites of equal shape and different calls share them. The result is the same, to rounding. It is for a ragged tensor with many modes
whose single calls are few or keep changing shape, and for a ragged Gauss-Newton product on the whole sample stack that must fit in
memory. In whole fits on a GPU it did not pay (the last item). What was measured:

- **Compile time grows with the number of modes.** Rough figures, on one CPU that was also running tests: a first call for `f` and `g`,
  ragged, rank 4, 500 samples.

  | Modes | Probes with first-order jets: one program | the same with `compiled=False` | Applies without jets: one program | the same with `compiled=False` |
  | --- | --- | --- | --- | --- |
  | 4 | 2.6 s | about 5 s | | |
  | 16 | 4.9 s | about 5 s | | |
  | 32 | 10.1 s | about 5 s | 1.6 s | 1.9 s |
  | 64 | 22.7 s | about 5 s | 2.3 s | 2.1 s |

  A later call with the same shapes was about 15 times faster as one program (probes, 64 modes: 0.23 s against 3.6 s).
- **Memory.** On one kind of GPU (NVIDIA A100; 48 calls, 6 and 8 modes, 300,000 and 1,000,000 samples) a ragged call as one program
  took 0.62 to 1.06 times the peak memory of `compiled=False` for the sweeps, the values, and the objective with its gradient, with and
  without jets. A ragged Gauss-Newton product called on its own took 1.1 to 1.6 times at the smaller size and 1.7 to 2.5 times at the
  larger. A uniform call took 0.48 to 0.68 times. On one CPU (6 modes of size 40, rank 8, 300,000 samples, one run each) the ragged
  figure was 2.1 to 2.7 times and the uniform one 0.7 to 0.95.
- **A whole fit with many modes, on that GPU.** Ragged, probes with first-order jets, a few Newton steps with `use_jit=True`: at 64
  modes the first run took 58.1 s with the default and 59.4 s with `Plan(compiled=False)`, and a second run 1.35 s against 20.5 s; at
  32 modes 28.0 s against 34.5 s, and 0.70 s against 10.7 s. Compiling cost more (46.5 s against 32.6 s at 64 modes), and running
  operation by operation cost more than that difference.

The sampling methods that call the engine (`probe`, `apply`, `entries`, their corewise derivatives, and the transposes of a frame) take the
same keyword: `x.probe(ww, compiled=False)`.

The setting concerns a call that contracts all its samples at once, on one device. A call in chunks or over several devices (the next two
sections) is one program whatever it says, and numpy ignores it.

`jax.disable_jit()`, jax's own switch, also runs the call operation by operation, a call in chunks included, for example to look at a value
in a debugger:

```text
with jax.disable_jit():
    f, g = sampling_variables('apply', frame, ww, ('f', 'g'), y=y, centers=centers)
```

Inside your own `jax.jit` the call is a part of your program. Under `jax.grad` or `jax.vmap` with no `jit` around them it runs
operation by operation: put the `jit` outside, `jax.jit(jax.grad(...))`.

## Many samples: some at once, the rest in sequence

The working memory of a call grows with the number of samples it contracts at once. With `chunk_ndim=k`, a chunk is
the last `k` axes of the sample stack, contracted together. With `W = W_seq + W_once` and `len(W_once) = k`, the call is made
on one chunk of the sample after another, over `W_seq`, and the chunks are combined: what is summed over the samples is
added up, and what keeps `W` is written into its place. So a sample with `W = (A, B)` and `chunk_ndim=1` runs `A` chunks of
`B` samples. `None`, the default, contracts all at once, and `0` takes one sample at a time.

The result is the plain call's, to rounding, whatever `k` is; only the memory and the time differ. It works with every
other argument. On jax the chunks are one `lax.scan` in the compiled program.

A fit passes this setting, and those of the next three sections, to every call it makes through its plan:
[The settings of a plan](fitting_and_optimization.md#26-the-settings-of-a-plan).

## Samples on several devices

The same splitting serves several GPUs. `mesh=mesh`, a `jax.sharding.Mesh`, says that the first axis of the sample stack is
split over the devices of the mesh, in equal contiguous parts. Each device makes the call on its own samples, and the sums are
added up over the devices.

```text
from jax.sharding import Mesh, NamedSharding, PartitionSpec

mesh = Mesh(np.array(jax.devices()), ('w',))
split = NamedSharding(mesh, PartitionSpec('w'))                   # the first axis, here that of W = (n,)
ww, y = ([jax.device_put(a, split) for a in arrays] for arrays in (ww, y))
f, g, mu = sampling_variables('probe', frame, ww, ('f', 'g', 'mu'), y=y, centers=centers, mesh=mesh)
```

| | Where it is |
| --- | --- |
| Arguments with sample axes: the sample, `y`, held variables, vectors and messages given for each sample | split along the first axis of `W`, wherever that sits in the array; one whose first sample axis is 1 is on every device |
| The frame, the centers, the directions, the two weights | a copy on every device, which jax makes |
| `f`, the norms, the blocks summed over the samples | on every device |
| Whatever keeps `W` | split as the sample is |

No sample is moved from one device to another. An array that is not laid out this way raises, and the message names it.
Inside your own `jax.jit` the layout cannot be seen, so there it is yours to get right: jax would move the samples without a
word. The number of samples along the first axis must be a multiple of the number of devices. It needs a jax with `jax.lax.pcast`, which 0.4.30 has not.

With `chunk_ndim` as well, each device runs its own part in sequence: `W = (8, 1000)` on four devices with `chunk_ndim=1` is two
chunks of 1000 samples on each.

## Which two operands are contracted first

Most steps contract three operands, such as `mu`, a core and a leaf, and run as two contractions of two. By default the first is the
pair with the smallest intermediate result. `first_pairs` says otherwise, step by step: a mapping from the string of a step to the two
operands contracted first, for example `first_pairs={'PWCa,Caib,P~WCi->PWCb': (1, 2)}` for the core and the leaf in every step
of `mu`. The strings are listed in `sampling_steps.THREE_OPERAND_STEPS`; any other raises. The result is the same to
rounding, and which order is fastest depends on the ranks, the number of samples and the machine.

## Loops over the jet orders, and over the sites

Two more settings say how a call is carried out. The result is the same, to rounding.

| Setting | What it chooses | Default | The trade |
| --- | --- | --- | --- |
| `over_orders` | How two full jets are multiplied: a `'loop'` over the orders, or a `'scan'` | `'scan'` on the uniform layout, `'loop'` on the ragged one | On jax, run time against compile time: the loop tends to run faster on a GPU, and its compiled program grows with the order. |
| `sites_at_once` | Whether the uniform layout on jax computes what each site makes on its own (`xi`, `eta`, the blocks) for all sites at once, or one site after another | `False` | Run time against working memory: all at once is faster and takes more. |

The sweeps (`mu`, `nu`) go from site to site either way. On the ragged layout, whose sites differ in shape, and on numpy
`sites_at_once` changes nothing.

## On a corewise point

A call may pass the point's own cores `(B, G)` where a frame `(D, U, L, R)` would go: a short way of writing the
frame `(B, G, G, G)` with the centers `(B, G)`, at which a call with the direction as `coordinates` computes the same
variables. There is then one basis on each edge, so names lose their basis:

| Grade | Names on a corewise point | What they are called on a frame |
| --- | --- | --- |
| plain | `xi`, `mu`, `nu`, `eta` | `xi`, `mu`, `nu_L`, `eta_D` |
| dot | `xi_dot`, `mu_dot`, `nu_dot`, `eta_dot` | `xi_dot`, `mu_dot`, `nu_L_dot`, `eta_D_dot` in the raw form |
| tilde | `xi_tilde`, `mu_tilde`, `nu_tilde`, `eta_tilde` | `xi_tilde`, `mu_tilde`, `nu_L_tilde`, `eta_D_tilde` |
| tilde-dot | `xi_tilde_dot`, `mu_tilde_dot`, `nu_tilde_dot`, `eta_tilde_dot` | `xi_tilde_dot`, `mu_tilde_dot`, `nu_L_tilde_dot`, `eta_D_tilde_dot` |

The direction is `core_directions` only; `xi_U_dot` and `mu_R_dot` do not exist, since there is no second basis
for them to be in. A name with a basis is unknown on a corewise point.

## Jets

The jet shape `order = (n_1, ..., n_m)` is a tuple of maximum orders, one per jet variable `s_1 ... s_m`;
`order = ()` is no jets. The inputs are then input jets: `ww[i]` has `m` leading jet axes, and its slot at the
multi-index `k` is the Taylor coefficient of `s_1^k_1 ... s_m^k_m` of the input vector. The line `w + s p` is the
input jet with the two slots `w` and `p`.

Every variable is then a polynomial in `s`, stored as its Taylor coefficients (not derivatives) on the box
`F = (n_1 + 1, ..., n_m + 1)`, on `m` leading jet axes, and the seven terms multiply as truncated polynomials.
The leaves `xi`, `xi_dot` and `xi_U_dot` have the input's own jet sizes, clipped to `F`.

A tilde or tilde-dot variable is a **dual jet, stored flipped**: reversed along every jet axis. Pairing a jet `a`
with a dual jet `c` is then the corner coefficient of a product, `sum_k a_k c_k = [s^n] (a(s) · flip(c)(s))`, so
the adjoint recurrences are the same truncated products as the forward ones.

## Types

A variable is an element of (a space of the network) ⊗ (a space of jets). Its type therefore has two factors, and
both can be read off its name. The tables of this section are checked against the library by its tests, and those
declarations are checked against what the engine computes.

### The arrows

An arrow shows the way a vector travels: out of a plain index and into a dual index. It is written as a sign on
each leg of an array: `-` where the arrow leaves the array (a plain index), `+` where it enters (a dual index). A
contraction is well typed when its two ends are the same edge, in the same basis, with opposite signs.

On an internal edge an object is neither plain nor dual in itself: it is plain for what it points towards and
dual for what it points away from. Plain and dual have a definite meaning only at the exterior, where something
enters or leaves the network: the inputs `w` are plain and point in; the outputs `z` and `r` are dual and point
out.

**Every arrow of a frame points away from its store, towards the hole.** As a map from its `+` legs to its `-`
leg, every frame core `M` satisfies `M Mᵀ = I`: the arrows are the orthogonality conditions.

| Core | Legs, in the order of its axes |
| --- | --- |
| `D[i]` | Tucker edge in `D`, `-`; mode edge, `+` |
| `U[i]` | bond `i` in `L`, `+`; Tucker edge in `U`, `-`; bond `i+1` in `R`, `+` |
| `L[i]` | bond `i` in `L`, `+`; Tucker edge in `D`, `+`; bond `i+1` in `L`, `-` |
| `R[i]` | bond `i` in `R`, `-`; Tucker edge in `D`, `+`; bond `i+1` in `R`, `+` |
| `V[i]`, `Vc[i]` | Tucker edge in `U`, `+`; mode edge, `+` |
| `H[i]`, `Hc[i]` | bond `i` in `L`, `+`; Tucker edge in `D`, `+`; bond `i+1` in `R`, `+` |

`V`, `H` and the centers sit in the holes, so every arrow enters them. The base point's cores `G[i]` have the legs
of `L[i]` but the last, `G[d-1] = Hc[d-1]`, which has those of `H`; `D_dot` and `G_dot` have the legs of `D` and
`G`.

A block has the legs of the core it stands for, with every sign flipped:

| Block | Its core |
| --- | --- |
| `V_tilde` | `V` |
| `H_tilde` | `H` |
| `V_tilde_dot` | `D` |
| `H_tilde_dot` | `G` |

On a corewise point the blocks `V_tilde` and `H_tilde` stand for `D` and `L`.

### The leg of a variable

The letter gives the edge and the usual basis. **A name with no basis travels with the arrows: its leg is `-`. A
name that carries a basis travels against them: its leg is `+`.** The grade does not change the leg.

| Leg | Variables |
| --- | --- |
| bond in `L`, `-` | `mu`, `mu_dot`, `mu_tilde`, `mu_tilde_dot` |
| bond in `L`, `+` | `nu_L`, `nu_L_dot`, `nu_L_tilde`, `nu_L_tilde_dot` |
| bond in `R`, `-` | `nu`, `nu_tilde` |
| bond in `R`, `+` | `mu_R_dot` |
| Tucker edge in `D`, `-` | `xi`, `xi_dot`, `xi_tilde`, `xi_tilde_dot` |
| Tucker edge in `D`, `+` | `eta_D`, `eta_D_dot`, `eta_D_tilde`, `eta_D_tilde_dot` |
| Tucker edge in `U`, `-` | `eta`, `eta_tilde` |
| Tucker edge in `U`, `+` | `xi_U_dot` |
| mode edge, `-` | `w`, `w_tilde`, `JtJp_seed` |
| mode edge, `+` | `z`, `y`, `r`, `Jp` |

The base point's chains (`nu_L`, `mu_dot`, the raw `nu_L_dot` and their tildes) reach bond `d` through
`G[d-1] = Hc[d-1]`, so their entry there is on bond `d` in `R`, an end bond.

For example, in `mu[i+1] = mu_term(mu[i], L[i], xi[i])`: `mu[i]` leaves on bond `i` in `L` (`-`) and enters `L[i]`
there (`+`); `xi[i]` leaves on the Tucker edge in `D` (`-`) and enters `L[i]` there (`+`); what comes out is the
remaining leg of `L[i]`, bond `i+1` in `L`, `-`, which is the leg of `mu[i+1]`.

For `apply` and `entries` the outputs and the seeds have no mode edge. On a corewise point a name carries no
basis and is read as the name it stands for on a frame: `nu` there has the leg of `nu_L`.

### The order factor

| Type | Which variables | What it is |
| --- | --- | --- |
| `P` | every plain and dot variable on an edge | a jet: slot `k` is the coefficient of `s^k` |
| `P* flipped` | every tilde and tilde-dot variable on an edge | a dual jet, stored reversed along every jet axis: slot `k` holds coefficient `n - k` |
| `Y*` | `z`, `y`, `r`, `Jp` | the measurements: `P ⊗ V_i*` per mode for `probe`, `P` for `apply`, a number for `entries` |
| `Y flipped` | `w_tilde`, `JtJp_seed` | an element of `Y`, the predual of the measurements (`P* ⊗ V_i` per mode for `probe`), stored flipped |
| `X*` | the blocks; `g`, `JtJp`, `Kp` | a covector of the core coordinates `X`, before any gauge projection; no jet axes |

The two factors agree at the exterior: `z` has a dual mode leg and is in `P ⊗ V_i*`; a seed has a plain mode leg
and is in `P* ⊗ V_i`. The type of every variable is the last column of the table in the module docstring of
{py:mod}`t3toolbox.backend.sampling.sampling_variables`.

### The maps

| Map | Type | |
| --- | --- | --- |
| the sampling map and its derivative | `S: X → Y*`, `J: X → Y*` | |
| the transpose | `Jᵀ: Y → X*` | takes an element of `Y` and applies no metric |
| the data metric | `M: Y* → Y` | the only Riesz map in the sampling layer: residual to seed, in one step, together with the flip |
| the flip | `Y → Y`, `P* → P*` | not a Riesz map: a storage convention, so that the adjoint recurrences are the forward products |
| the core Riesz map | `X* → X` | the identity on arrays; applied outside the engine, before the gauge projection |

## Shapes

Every variable at index `i` has the shape `P + W + [K] + C + [(r0,)] + (size,) + [(rd,)]`:

| Group | Meaning |
| --- | --- |
| `P` | the jet axes; `()` when `order = ()` |
| `W` | the sample stack |
| `K` | the stack of directions, present on what is linear in a direction: the dot and tilde-dot grades, `Jp`, `JtJp_seed`, `JtJp`, `Kp` |
| `C` | the stack of base points |
| `[(r0,)]`, `[(rd,)]` | the open boundary legs a variable carries ([boundary data](#boundary-data)), around its own axis |
| `size` | the size of the cut edge in the variable's basis: `rL_i`, `rR_i`, `nD_i` or `nU_i`; `rG_i` for the base point's chains (`nu_L`, `nu_L_tilde`, `mu_dot`, `mu_tilde_dot`, `nu_L_tilde_dot`, and `nu_L_dot` in the raw form: `rL_i`, except `rR_d` at bond `d`; `nu_L_dot` in the frame's form is `rL_i` at every bond); `N_i` for `w`, `w_tilde`, `z`, `Jp` |

A block has the shape of the core it stands for, with `[K] + C` in front, and `W` first when the samples are not
summed. The table of every variable's shape and algebraic type is in the module docstring of
{py:mod}`t3toolbox.backend.sampling.sampling_variables`.
