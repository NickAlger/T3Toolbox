# S3: the sampling engine under the working design

_Scout lane 3, 2026-12-11. Nothing in the library was changed. "Today" is `t3toolbox/backend/sampling/` at
`74693000`. The plain-numpy check is `S3_check.py` beside this file (it imports nothing of the library); its output is
quoted where used. Paths below are relative to the repo root; `sv` is `backend/sampling/sampling_variables.py`, `st`
is `backend/sampling/sampling_steps.py`, `ref` is `backend/reference/sampling_definitions.py`._

The working design (PRINCIPLES.md): stores keep `d` cores; environments keep `d + 1` entries indexed by bond; the
frame's end cores `L[d-1]`, `R[0]` are genuine (no point in them); the point comes as centers `(Vc, Hc)`; each boundary
leg is closed by an argument (`left_boundary=`, `right_boundary=`; default ones; `None` open; an array).

One fact that runs through every section, checked in `S3_check.py`: with genuine end cores, the two end bonds each
carry two bases that **no longer coincide**. Today `L[d-1]` and `R[0]` are carriers whose outer legs are the tensor's
legs, so `rL_d = rR_d` and `rL_0 = rR_0` by accident. Under the design, bond 0 in `L` and bond `d` in `R` are the
tensor's legs (`left_ranks[0]`, `right_ranks[d]`); bond 0 in `R` and bond `d` in `L` are internal to the frame and
of other sizes (`S3_check.py`: `left_ranks = [7, 3, 4, 3, 6]`, `right_ranks = [6, 3, 4, 3, 7]` for a T3 with end
ranks 7 and 7).

---

## 1. The boundary in the engine today, and what each place becomes

### 1.1 The places

| Place | Code | What it does today | Under the design |
|---|---|---|---|
| `start_ones` | `st:1088-1101`; chosen by `start='ones'` on `mu`, `nu`, `nu_L` (`sv:413-415`) | the plain chains start from the ones vector of the end bond | starts from the boundary vector: `mu[0] = b_left`, `nu[d] = nu_L[d] = b_right`. Open: the identity, the leg carried as an axis (section 2). One function taking a vector (or `None`) instead of a size |
| `start_zeros` | `st:1104-1114`; `start='zeros'` on every tilde (probe), dot and tilde-dot sweep and the twins (`sv:434-444, 467-474, 503-506, 557`) | zero vector of the end bond | **unchanged in value.** It is the second part of a block-chain pair (dot chains), or "the seed at none of the inputs" (probe tildes). Sizes come out right with no change: `_run` reads the size off the swept store's own end core (`sv:1543`), so `mu_R_dot[0]` gets `R[0].shape[-3] = right_ranks[0]` and the frame's `nu_L_dot[d]` gets `L[d-1].shape[-1] = left_ranks[d]`, which is what the block chain says |
| `start_node` | `st:1117-1124`; apply's `nu_tilde`, `nu_L_tilde`, `_Jp.nu_tilde` start from `w_tilde` (`sv:536, 539`) or `JtJp_seed` | the seed times ones on bond `d` | the seed times `b_right`; open right: the seed itself (it then carries the leg) |
| `close_step` | `st:943-955`; apply's `z` (`sv:532`) and both `Jp` routes (`sv:551-552`) | `sum(bonds[-1], axis=-1)`: the only sum over a boundary axis in the engine | contraction of the last entry with `b_right`; open right: the last entry itself. **Its reader of `z` must change** (section 3): `mu[d]` over the genuine `L[d-1]` is no longer the point |
| start masks, uniform | `sv:1551-1553` with `_STORE_FAMILY` (`sv:1609`) | the start is masked by row 0 of the swept store's bond family (left sweep) or row `d` (right sweep) | still right for `mu` (`left[0]`), `nu` (`right[d]`), `mu_R_dot` (`right[0]`) and the frame `nu_L_dot` (`left[d]`). **Wrong for the point's chains**: `nu_L` and its grades sweep the point's cores, whose bond `d` is in `R`; their start needs `right[d]`, not `left[d]`. A given boundary vector is an input and is masked on entry like every other (`_UNIFORM_MASKS`, `sv:1593`) by `left[0]` and `right[d]` |
| bond families, uniform | `_UNIFORM_MASKS` `'lo'`/`'hi'` (`sv:1593-1601`), `_SIZE_MASKS` (`sv:1604`) | `d + 1` rows per family | unchanged; the end rows now mean what they say (one internal, one exterior at each end) |
| sizes | `_bonds` (`sv:1120`), `_read_setting` (`sv:1210-1220`) | `rL`, `rR` of length `d + 1` off `L`, `R` | unchanged for `L`, `R`. One more family is needed for the point's own cores (section 3): `(left_ranks[0..d-1], right_ranks[d])` |
| docstrings | `sv:32-34, 151-156`, `st:32-34, 46-48`, `docs/sampling_variables.md:25-26, 170, 289-293` | "the ones that close the end bond" | "the boundary vector" |

Nothing else in `backend/sampling/` closes a TT boundary leg. `jets.py`, `packing.py` and `data_preparation.py` work in
the data space only (searched for `bond`, `boundar`, `tail`). The ones in `ut3_sampling.py:96-102` are mode inputs,
not boundary vectors.

### 1.2 The engine's boundary data, as the block chain gives it

| Chain | Incoming entry (the start) | In the block chain |
|---|---|---|
| `mu` (frame `L`) | `mu[0] = b_left` (bond 0, `L`: the tensor's leg) | first part of the left pair `[b_left, 0]` |
| `mu_R_dot` | `mu_R_dot[0] = 0` (bond 0, `R`: internal, size `right_ranks[0]`) | second part of `[b_left, 0]`; read once, through the genuine `R[0]`, times zero |
| `nu` (frame `R`) | `nu[d] = b_right` (bond `d`, `R`: the tensor's leg) | second part of the right pair `[0, b_right]` |
| frame `nu_L_dot` | `nu_L_dot[d] = 0` (bond `d`, `L`: internal, size `left_ranks[d]`) | first part of `[0, b_right]` |
| point chains `nu_L` | `b_right` (bond `d` of the point's own last core, which is in `R`) | the point as a T3 closed by the same vector |
| raw dot `mu_dot`, `nu_L_dot`; tilde-dots | `0` | the derivative of the boundary data: the boundary is not a parameter |
| probe tildes `mu_tilde`, `nu_tilde`, `nu_L_tilde`, `_Jp.*` | `0` | "the seed in place of one of no inputs" |
| apply tildes `nu_tilde`, `nu_L_tilde` | `w_tilde · b_right` | the seed sits on the right closing |
| apply twin `_Jp.nu_tilde` | `JtJp_seed · b_right` | the same |

So the left pair and the right pair of PRINCIPLES item 3 are exactly today's start columns, with `ones` read as the
boundary vector. The zero starts were already the block chain's zeros. `S3_check.py` C3 runs the frame form on
genuine end cores with `mu_R_dot[0] = 0` of size `right_ranks[0]` and matches the dense tangent closed by `b_left`,
`b_right` (`4.6e-16`).

---

## 2. Open legs

### 2.1 What gains a leg

A sampled value is linear in each boundary vector, so "open" is "the boundary vector ranging over a basis": each
output that is a value gets one axis per open leg, and each output that is a pairing contracts it.

| Gains the open leg(s) | Unchanged in shape |
|---|---|
| `z`, `r`, `y`, `w_tilde`; `Jp`, `JtJp_seed`; the full weight (it has `z`'s shape) | `f`, `r_block_sumsq`, `Jp_norm_sq` (sums over the data space, legs included) |
| the plain chains on the side that reaches the open end: `mu` family carries the left leg, `nu`/`nu_L` the right | `g` and its blocks, `JtJp`, `Kp` and their blocks: each is `<seed, J·>` and the seed carries the legs, so they are contracted inside the readout |
| the trunks `eta`, `eta_D` and their dots: both open legs | the leaves `xi`, `xi_U_dot`, `xi_dot` |
| the dot chains as their plain chains | the block weight (one number per block) |
| **the tilde chains carry the leg of the far side**: `mu_tilde` the right leg, `nu_tilde` the left, `xi_tilde` both, `eta_tilde` none | |

The last row is the one that needs care. The seed has both legs (it is the dual of `z`). In `mu_tilde` the seed's left
leg is contracted with the left boundary of the chain, and its right leg is still open; it is closed in the readout
against `nu`'s open right leg. Each of `H_tilde`'s three terms pairs one leg on each side (`sv`'s readouts at
`st:272-300`). For apply, the seed starts the right chain: with the left leg open, `nu_tilde[d] = seed ⊗ b_right`
carries the left leg to the readout, where `mu` meets it. `S3_check.py` C4 does this on a T3 with both legs open:
`z` has shape `W + (r_0, r_d)` and matches the dense tensor with open legs (`7.9e-16`), and `<c, J Ġ> = Σ <H_tilde,
Ġ>` with the blocks summed over the legs (`2.1e-14`).

### 2.2 Where the leg goes: two ways to build it, one convention to choose

| | (a) a leg axis in the steps | (b) the leg as extra samples |
|---|---|---|
| What | two new group letters in the step strings, one per leg, on the operands that carry it (above table) | the start is the stack of unit vectors of the leg, laid along the sample stack: `W' = W + (open legs)`; the leaves broadcast over the new axes |
| Position in the output | after `C`, in network order around the edge: probe `z[i]`: `P + W + [K] + C + (left, N_i, right)`; apply `P + W + [K] + C + (left, right)`. Matches `to_dense(None, None)` in PRINCIPLES | inside `W`, innermost: `P + W + (left, right) + [K] + C + edge` |
| Contraction in `g`, `f` | written in each readout string | free: the blocks and `f` already sum over `W` |
| Cost | `mu` sweeps times the left size, `nu` sweeps times the right, trunks times both | every sweep times both sizes |
| Work | every step: the 92 `jet_contract` calls in `st`, each operand placed by the table above; `_shape` and the shape table | the drivers, `_read_setting`, `_shape`; no step changes |
| `sum_over_samples=False` | blocks per sample, legs summed | blocks per sample and per leg value |

My recommendation: decide the position first, since it is public. Position (a) matches `to_dense`; (b) is the
smallest build. If (a)'s position is chosen, the strings are the honest way to get it. The group letters need names
(candidates: the existing upper-case group style with two unused letters; the maintainer's call).

### 2.3 What else open legs touch

- The data space: `packing._check_against_z` (`packing.py:882`) and the shapes it is given, `pack_vectors` /
  `pack_batch`, `data_preparation.py`'s builders, `fitting._y_metric_y_terms` and the edge count
  `fitting.py:709` (`edge = 1 if probe else 0` becomes `1 + open legs` or `open legs`).
- `_read_setting`'s reading of a held `Jp`'s `K` slices by position from the end (`sv:1222-1231`); it must skip the
  leg axes under (a).
- `HeldVariables` shapes of the per-mode variables and the chains.

### 2.4 Is anything ill-defined?

Not in the engine. Every output is defined for any boundary treatment, and nothing needs a closed leg. What is a
convention, not a definition:

- **Which side carries the apply seed.** Today the seed sits on bond `d` and `_ZERO_NAMES` (`sv:609-616`) says so.
  With the left leg open the seed could as well start the left chain; keeping it on the right keeps `_ZERO_NAMES` and
  makes the right tilde chains carry the left leg.
- **The leg position** (2.2).

One thing **outside the engine but in my area does not fit the principle**: the ambient transposes
(`apply.t3_apply_ambient_transpose`, `apply.py:95-137`, and the probe and entries ones) return a T3 (CP factors) of
the adjoint. With open legs the adjoint is a tensor with legs, so the returned T3 means "read me with `None`
boundaries", and since boundary treatment is an argument and not data, nothing in the returned object records it. Every
function whose output is itself a T3 meant with a given boundary treatment has this gap.

Also a question, not a problem: may a boundary vector carry a stack? `C + (size,)` (one per base point) is natural and
costs nothing (the starts already have `C`). `W` (one per sample) is exactly a segment's incoming data (section 5).

---

## 3. The graph under the working design

### 3.1 Which rows change

With genuine end cores, every row that reads `L` or `R` **as the frame** is right as it stands: `mu`, `nu`, `eta`,
`mu_tilde`, `nu_tilde`, `eta_tilde`, `mu_R_dot`, `_frame.nu_L_dot`, `_frame.eta_D_dot`, the frame `Jp` routes, the
`_Jp.*` twins (`sv:411-418, 430-438, 464-472, 491-494`). The three dot steps need no omission rule: the carry terms
through `R[0]` and `L[d-1]` exist and multiply a zero start (C3).

Every row that reads `L` **as the base point's TT cores** is wrong, because `L[d-1]` is no longer the point's last
core. Those rows:

| Kind | Rows reading `L` as the point | Today's lines |
|---|---|---|
| probe | `nu_L`, `eta_D`, `nu_L_tilde`, `eta_D_tilde`, `_eta_D_tilde_top`, `mu_dot` (both its `L` reads), `_raw.nu_L_dot`, `_raw.eta_D_dot`, `mu_tilde_dot`, `nu_L_tilde_dot`, `eta_D_tilde_dot`, `_eta_D_tilde_dot_top` | `sv:415, 417, 441-446, 473-478, 502-513` |
| apply | `nu_L_tilde`, `eta_D_tilde`, `_eta_D_tilde_top`, `nu_L_tilde_dot`, `eta_D_tilde_dot`, `_eta_D_tilde_dot_top` | `sv:539-541, 556-562` |
| apply | `z = close_step(mu)` | `sv:532` |
| both | `core_directions = (D_dot, L_dot)`: `L_dot[d-1]` has the shape of the point's last core | `sv:762, 772, 1291` |

`mu_dot` and `mu_tilde_dot` matter here although they are left sweeps: their last step reads `L_dot[d-1]`, which has
the point's last-core shape, so the carry core at site `d-1` must be the point's too (else the shapes do not meet).

Apply's `z` is the subtle one. `mu` must keep reading the frame's `L`: `mu`, `nu`, `eta` are held across queries at one
frame (`fitting.py:65`, `_HOLD_LIST`) and must not depend on the centers. So `mu[d]` is the frame's left basis at
bond `d`, not the point, and `z` needs its own closing step through the point's last core:
`z = mu_term(mu[d-1], Hc[d-1], xi[d-1]) · b_right`. That is a whole step reading `mu[d-1]`, `Hc`, `xi` and `b_right`;
`close_step` already reads `bonds[-1]` (`st:955`), so this is the same kind of step, not a new driver. The two apply
`Jp` routes stay `close_step` (now `· b_right`): `mu_R_dot` sweeps the genuine `R` to bond `d` (in `R`, the tensor's
leg), and `mu_dot`, once it sweeps the point's cores, does too.

### 3.2 Two ways to give the point rows the point

**(i) A store of the point's own TT cores, made at entry**: `G = (L[0], …, L[d-2], Hc[d-1])` (GRAPH.md's `G`, the name
the maintainer settled). The point rows read `G` for `L`; `G_dot` replaces `L_dot`; on a T3 call `G` is the T3's
cores and `L` is bound to them too, so the corewise derivation needs no rename of stores.

**(ii) The frame's own `L` with a right boundary vector that is not `b_right`**: the point is `L[0] ⋯ L[d-1] · T_d`,
with `T_d` the matrix from bond `d` in `L` to the tensor's leg, so the point rows are the T3 graph on `(D, L)` closed by
`v = T_d b_right`.

| | (i) store `G` | (ii) `(D, L)` with `v = T_d b_right` |
|---|---|---|
| Needs from the data | `Hc[d-1]` (in the centers) | `T_d`, which is not in the data. From the data it is `L[d-1]ᵀ·Hc[d-1]`, right only when `L[d-1]` is orthonormal and `Hc[d-1]` lies in its range. `S3_check.py` C1: exact on a frame from orthogonalization (`2.2e-15`); with any other `L[d-1]` it is wrong by `4.5` relative, while (i) stays at `2.2e-15`. An analytic requirement inside an algebraic function, or a new kind of center (a bond matrix) |
| Needs from the rule language | a store bound at entry from two others (GRAPH.md 4.5); a size family for it, `(left_ranks[0..d-1], right_ranks[d])`; on uniform its masks and a common width (GRAPH.md Q4, still open: the last core's right leg is in `R`'s padded width, the others in `L`'s) | a start that is a computed vector per call; nothing else. No width issue on uniform |
| Rows | about 18 rows read `G` for `L` (3.1) | the same rows read `L` with a different start |
| The exact Hessian's curvature rows | served directly: `G_dot[d-1]` and `H_tilde_dot[d-1]` (the `Kp` block) have the shape of `Hc[d-1]`, the left-canonical parametrization's last core | **not served.** The curvature differentiates the left-canonical parametrization `(D, L[0..d-2], Hc[d-1])` along raw core directions; its last core has its right leg in `R` (`right_ranks[d]`). (ii)'s last core `L[d-1]` has it in `L` (`left_ranks[d]`). A direction `G_dot[d-1]` is not a direction of `L[d-1]` with `v` held; it can be forced through a rank-one change of variables (`L_dot[d-1] = (G_dot[d-1] b_right) ⊗ v / |v|²`, and back for the block), which fails at `v = 0` (the zero point) and has no meaning with the right leg open |

**Recommendation: (i).** It is the simpler of the two once the curvature rows are counted, it asks nothing analytic
of the frame, and it is what GRAPH.md already worked out. (ii) is attractive only for the plain point rows on the
uniform layout.

### 3.3 What changes in the declared types for (i)

The point's chains end in the other basis. Entry `d` of `nu_L`, `nu_L_tilde`, the raw `nu_L_dot`, `nu_L_tilde_dot`,
`mu_dot` and `mu_tilde_dot` is on bond `d` in `R` (`right_ranks[d]`), while today's table declares `rL` at every bond
(`sv:805, 820, 825-831`). Today the two sizes coincide (carrier); under the design they differ (C2: `mu[d]` has 6,
`nu_L[d]` has 7). So these six names need a size family of their own (`(rL_0..rL_(d-1), rR_d)`, an internal key; a name
such as `rG` is the engine's own, not public), and `H_tilde_dot`'s shape key `'HL'` (`sv:835, 1388`) becomes the shape
of `G[i]`. PRINCIPLES item 1's "these are today's shapes" holds for the counts, not for these end sizes.

---

## 4. What is unused on a whole call

Closed or open, on a call over the whole chain:

| Entry | Unused because | What it is |
|---|---|---|
| `mu[d]`, `mu_tilde[d]`, `_Jp.mu_tilde[d]` (frame `L`, bond `d` in `L`) | it meets the `0` of the right pair `[0, b_right]` | outgoing data of a segment (the frame's left chain) |
| `nu[0]`, `nu_tilde[0]`, `_Jp.nu_tilde[0]` (frame `R`, bond 0 in `R`) | it meets the `0` of the left pair | outgoing data of a segment |
| `mu_R_dot[0]`, frame `nu_L_dot[d]` | zero; read once, through `R[0]` and `L[d-1]`, times zero | incoming data that is zero |
| `mu_R_dot[d]`, frame `nu_L_dot[0]` (bond `d` in `R`, bond 0 in `L`: the tensor's legs) | probe: unused; apply reads `mu_R_dot[d]` for `Jp` | outgoing data; paired with the boundary vector it is apply's `Jp` (either one gives it) |
| point chains `nu_L[0]`, `nu_L_tilde[0]`, raw `nu_L_dot[0]`, `nu_L_tilde_dot[0]`; `mu_dot[d]`, `mu_tilde_dot[d]` on probe | no output reads them | outgoing data of the point's chains (`nu_L[0]` with `b_left` is apply's `z`) |
| `xi[0]` and the direction's leaf at `d = 1`, probe | as GRAPH.md 9.1 (ii) | degenerate, unchanged |

**The genuine end cores themselves are read by no output of a whole call.** `L[d-1]` is read only by the last step of
`mu`, `mu_tilde`, `_Jp.mu_tilde` (outgoing entries) and by the zero-start step of the frame `nu_L_dot` and the
`L`-term of `_frame.eta_D_dot` at `d-1` (times zero); `R[0]` likewise. In the block chain, `L[d-1]` appears only in
terms with the slot beyond site `d-1`, and `R[0]` only before site 0: there are none. `S3_check.py` C3 replaces both by
noise and `Jp` does not move (`4.6e-16`); C1 shows `z` through `Hc[d-1]` does not read `L[d-1]` either. They are data
for cutting and joining only.

**Should the drivers skip the step whose outgoing entry is not wanted?** They could: the closure knows statically
whether any reader takes the far entry (only a wanted or held-out variable, or a whole step such as `close_step`,
reads it; site rows read `0..d-1` or `1..d` through `_at_sites`, `sv:1515`). The saving is one step of `d` per sweep.
I would not: it makes a variable's count depend on the call (`d` or `d + 1` entries), which the shape table, the held
checks and the uniform scan all assume fixed, for a saving of `1/d` of the sweeps.

---

## 5. Segments in the engine

A segment of sites `a..b` is sampled from **incoming data at both ends**: for every left chain its entry at bond `a`,
for every right chain its entry at bond `b+1`. For the whole chain these are today's starts (1.2). For an inner cut
they are the other segment's outgoing entries, and they are **per sample**: `mu[e]` has `P + W + [K] + C + (size,)`
(C5: shape `(3, 4)` for `W = 3`).

| Piece | Cheap or new | What it takes |
|---|---|---|
| outgoing data as outputs | cheap, there today | the far entries are public entries of public chains: want `mu`, take `[-1]`. The private twins `_Jp.mu_tilde`, `_Jp.nu_tilde` and `_frame.nu_L_dot` cannot be wanted (`sv:15-16`): they would need public names |
| incoming data as inputs | small | a start that is a given array of the variable's entry shape. `start_node` (`st:1117`) is the precedent: a start computed from data, though today only a node times ones. The `start` column already names a node, so naming an argument is one more case |
| relation to `HeldVariables` | different | a held variable is a whole variable, a leaf of the closure (`sv:974`); incoming data is one entry from which the sweep still runs. Holding cannot express it; a new argument can. It needs a name: candidates `incoming=` (a record with one entry per chain), or `left_boundary=` / `right_boundary=` widened from a vector to a record of the left and right pair's entries, since the block chain's boundary data *is* the pair `[mu, mu_R_dot]` and `[nu_L_dot, nu]` |
| reproducing the whole | yes, in rounds | the chains of one segment need the other's outgoing data, and some of that depends on the whole: the probe seed of a mode needs `z` there, which needs both sides; the apply `z` is one pairing across the cut. So two segments reproduce the whole when called in rounds that follow the graph: plain chains across, then `z`, `r`, the seed, then the tilde chains across, then the blocks. `S3_check.py` C5 does this for apply `z` (`1.1e-15`) and the blocks of `g` (exact) |
| the point in a segment | needs care | a segment that does not reach site `d-1` has no `Hc[d-1]`: its point rows read `L`, and the point enters through the incoming right data. `G` is not a slice of the frame (PRINCIPLES item 4 is about the frame and the centers separately; the point's cores are made at entry) |

What is new is the round structure: one call of the engine today computes everything wanted in one closure. Sampling
by segments is a driver above the engine that calls it per round, or a closure that can stop at a cut. I would build
the incoming-data argument and the public names, and leave the rounds to the code that wants segments.

---

## 6. The dense reference, the declared types, the docs page

**The dense reference** (`ref`).

| Place | Change |
|---|---|
| `_subnetwork` (`ref:460-489`; ones at `475`, `478`), `_left_side` / `_right_side` at the end bond (`ref:500-502`, `515-517`), `_tensor` (`ref:542-557`) | ones become `b_left`, `b_right`; `None` leaves the bond letter in the output. With these four, open legs come for free in every definition |
| `_frame_form` (`ref:577-591`) | none: `L[:j] + [H[j]] + R[j+1:]` is the block chain once the stores are genuine |
| `_raw_form` (`ref:594-608`), `_z` (`ref:674-679`), `nu_L`, `eta_D` and the curvature (`_Kp_by_*`, `ref:901-953`) | the point's cores `G = L[:d-1] + [Hc[d-1]]` for `S.L` |
| `_seeded` (`ref:627-638`) | the apply seed multiplies `b_right`, not ones |

**The declared types** (`_CORE_LEGS`, `sv:862-870`; `_leg`, `sv:881-899`; `tests/test_sampling_typed.py`).

- `G` needs legs, and they are not uniform in the site: `G[i] = L[i]` for `i < d-1`, but `G[d-1] = Hc[d-1]` is a hole
  (every arrow enters; its right leg is bond `d` in `R`, `+`). `_CORE_LEGS` is "a core at site `i`" with offsets only,
  so it needs a per-site exception or a separate entry for the last core. The same for `H_tilde_dot`'s legs.
- The end entries of the point's chains have a different leg from the rest: `nu_L[d] = b_right` is bond `d` in `R`
  with sign `-`, while `nu_L[i < d]` is bond `i` in `L` with `+`. `_leg(name)` returns one leg per name; it needs the
  index for the end entry.
- The boundary vectors get legs: `b_left` bond 0 in `L`, `-`; `b_right` bond `d` in `R`, `-` (plain inputs that point
  in, like `w`).
- The legs test gains: test 1 (`:554-572`) can include `L[d-1]` and `R[0]`, now orthonormal ("hold the point and are
  left out" goes); tests 2 and 3 (`:593`, `:616-628`) leave the end bonds alone because they are "closed by ones"; with
  the boundary vectors moved as inputs, the change of basis can cover the end bonds too, which tests what is new.

**The docs page** (`docs/sampling_variables.md`): the bonds paragraph (`:25-26`, boundary vectors, open legs); the
frame table and "The base point is `(D, L)`" (`:29-49`: `G`, centers `(Vc, Hc)`, `(D_dot, G_dot)`); the example
(`:116-131`): "pairing `mu[i]` with `nu_L[i]` gives the same number at every bond" fails at bond `d` (C2: sizes 6 and
7), so it runs over bonds `0..d-1`; "the vector of ones" (`:170`); apply's seed (`:289-293`); the legs tables
(`:346-384`) with `G`'s last core and the boundary vectors; shapes with open legs (`:417-431`).

**Wrappers and frontend**: `left_boundary`, `right_boundary` pass through every caller of the engine: `probing.py`,
`apply.py`, `entries.py`, `ut3_sampling.py`, `utv_sampling.py` (37 call sites), the sampling methods of
`TuckerTensorTrain` (`tucker_tensor_train.py:3448-4175`), `T3Tangent` (`manifold.py:693-973`), the uniform twins,
and the least-squares oracle (`fitting.py:650-692`), where the boundary vectors would be fields of the oracle (they
are parameters of the objective, so not closures: `docs/contributor/parameters_not_closures.md`). `Vc=` becomes
`centers=` there (`fitting.py:655, 686`).

---

## 7. Size, against GRAPH.md's plan

**No longer needed** from GRAPH.md:

| GRAPH.md | Why it goes |
|---|---|
| 4.1 stores declaring the sites they cover; `L`, `R` with `d − 1` cores | stores keep `d` cores |
| 4.2 site-indexed environments, `_count = d`, the four size cases of 3.1, `'bond' → 'site'` | `d + 1` entries by bond, as today |
| 4.4 Q1, the omission of missing-core terms (A), (B) or (C); its changes to `mu_dot_step`, `nu_dot_step`, `eta_dot_step`; the three-piece uniform maps | no core is missing (C3) |
| 7.1-7.3 the type changes of 13 `HeldVariables` fields and of every chain's index meaning (`new nu[i] = old nu[i+1]`) | indices unchanged |
| 3's docs consequence (a cut is `mu[e+1]` with `nu_L[e]`) | a cut stays one bond index |
| 6 "`_STORE_FAMILY` goes" | it stays right for the frame chains; it gains an entry for `G` |
| 9.3 the choice for `mu_R_dot[0]` and the frame `nu_L_dot[d-1]` | they are ordinary zero starts through genuine cores |

**Still needed**, in the same form or smaller: the store `G` made at entry and about 18 rows reading it (GRAPH.md 2.1,
2.2); `centers=(Vc, Hc)` and `G_dot`; apply's `z` through `Hc[d-1]` (GRAPH.md's Q2, now one whole step and not a
driver); the uniform width of `G`'s last core (Q4); the new size family of the point's chains (3.3, new: under the old
plan the end entries were removed instead).

**New with the working design**: boundary vectors as inputs (three steps, `_run`'s start, the uniform masks, the shape
checks, and a pass-through argument on every wrapper); open legs (2.2: a public position to decide, then either every
step string or the drivers, plus the data space in `packing`, `data_preparation`, `fitting`); the per-entry legs in
`_CORE_LEGS` / `_leg`; segments only if wanted (5).

On balance the engine's own change is smaller than GRAPH.md's plan: the hard part of that plan (coverage, omission,
re-indexing of every chain and every held field) is gone, and what replaces it is mostly the boundary argument, which
is plumbing, and open legs, which is the one real piece of design left.

---

## 8. Where PRINCIPLES.md and the code disagree

- **"These are today's shapes" (item 1).** True for the counts. Not for the end entries of the point's chains
  (`nu_L[d]` and five others, 3.3) nor for `H_tilde_dot[d-1]`: today `rL_d = rR_d` only because `L[d-1]` is a
  carrier. Under the design those entries are in the other basis and of another size.
- **Item 3's right pair `[nu_L_dot, nu]`** is the frame form only. The public name `nu_L_dot` is routed to the raw
  form whenever `core_directions` is given (`sv:448-449`), so the pair holds for `_frame.nu_L_dot`, a private node.
- **Item 2's genuine end cores** are never read by a whole-chain output (section 4, C3). Not a contradiction, but the
  engine cannot see whether they are right: only cutting and joining can.
- **Item 5 ("a sampling map carries the leg to its output")** holds for the values. The transposes and the blocks
  contract it, and the ambient transposes return a T3 that has no place to record that its legs are open (2.4).
