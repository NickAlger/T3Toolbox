# M5: the sampling engine, its entries, the dense reference, and the tensor class's corewise methods

Lane brief: map SPEC §5 (and §3.1, §3.6, §6 where they reach this area) onto
`backend/sampling/sampling_variables.py`, `sampling_steps.py`, `probing.py`, `apply.py`, `entries.py`,
`ut3_sampling.py`, `utv_sampling.py`, `backend/reference/sampling_definitions.py`, the corewise sampling methods of
`tucker_tensor_train.py` / `uniform_tucker_tensor_train.py`, and the tangent sampling methods of `manifold.py` /
`uniform_manifold.py` as callers. Paths below are relative to `/home/nick/repos/T3Toolbox/t3toolbox/` unless they start
with `tests/` or `docs/`.

Scripts I ran (kept in `/tmp/claude-1000/s/525195514197/scratchpad/design/m5/`):

- `consumers.py`: walks `sv._GRAPHS`, prints for every manifold row the stores it reads and, for every bond variable it
  reads, at which bonds (from the driver and `_BOND_OFFSET`); then every bond variable's consumers.
- `carriers.py`, `carriers_frame.py`: on a `d = 4` frame from `t3_orthogonal_representations` (squashed; boundary sizes
  all 1, `L[d-1] == Hc[d-1]` and `R[0] == Hc[0]` exactly), perturb only `L[d-1]`, then only `R[0]`, and report which
  public variables change, **bond by bond**, for every kind, with and without `Vc`.
- `adapter.py`: the staged route's claim. Replace `L[d-1]` and `R[0]` with **zero cores** and compare against the
  carriers: `xi, mu[0..d-1], nu[1..d], eta, xi_U_dot, mu_R_dot, nu_L_dot (frame form), eta_D_dot (frame form), Jp,
  Jp_norm_sq` and `JtJp` (held seed) are **bitwise equal** for probe, apply and entries.

---

## 0. The findings in brief

1. The design's "the plain sweeps fit without early stops" is right for the plain sweeps on their own, but three things
   follow that the SPEC does not say. (a) The **public** variables `mu`, `nu`, `mu_tilde`, `nu_tilde` (and the private
   `_Jp.mu_tilde`, `_Jp.nu_tilde`) each lose one end bond: today `d + 1` arrays, under shortened sweeps `d`, with
   `nu` and `nu_tilde` then covering bonds `1 … d`. That changes their types, `HeldVariables`, the docs' "`mu[i]` and
   `nu[i]` sit on bond `i`, for `i = 0 .. d`", and every index of them. (b) The **frame-form dot sweeps**
   (`mu_R_dot` through `R`, `_frame.nu_L_dot` through `L`) and `_frame.eta_D_dot` need all `d` sites. They read
   `R` at site 0 and `L` at site `d−1`, where the design has no core. Today those reads are multiplied by a zero carry.
   (c) The apply and entries kinds' `z` reads `mu` at bond `d`, which the frame no longer reaches, so it needs a new
   route through the last TT center.
2. **The staged route works and is bitwise.** An adapter at the engine's entry assembles the internal stores
   `L_int = L + (Hc[d−1],)` and `R_int = (Hc[0],) + R`. Without centers it uses zero cores in those two slots. With
   it, the graph, the steps and every table stay untouched (measured, §5). With centers given it reproduces today
   exactly, since today's carriers equal those two centers.
3. **A new store name is needed only if the sweeps are shortened** (slice 2): rows then read both the frame's `L`
   (`d − 1`) and the base point's TT cores (`d`). Candidates are in §2.
4. **Ragged `xmap`/`xscan` take their length from the first operand and truncate the others silently**
   (`backend/base/common.py:144-186, 221-253`). A store of `d − 1` cores passed into today's drivers does not raise
   on ragged. It pairs `R`-at-site-1 with `xi`-at-site-0 in the `mu_R_dot` sweep and returns a wrong answer with no
   error. This is the worst off-by-one trap in this area; the uniform layout would raise instead.

---

## 1. Which rows read what (probe and apply manifold graphs)

Facts: `consumers.py` (graph reading) and `carriers.py` (measured), which agree.

Notation. "frame" means the row needs only frame stores (`D`, `U`, and the internal `L`/`R` cores). "G" means the
base point's `d` TT cores (left cores plus the last TT center). "Hc[0]" means the first TT center (today `R[0]`).
"via z" means the row depends on `z` through `r`/`w_tilde` and so needs whatever `z` needs, unless `r`, `z` or
`w_tilde` is held. Site ranges are where the store is read. "× 0" marks a read multiplied by a zero carry, which
contributes nothing.

### 1.1 Probe graph (`sv._GRAPHS['probe', '_manifold']`, table at `sampling_variables.py:43-102`)

| Row | Driver | Store reads (sites) | Bond variables consumed | Under the design needs |
|---|---|---|---|---|
| `xi` | site | `D` 0..d−1 | – | frame |
| `mu` | left | `L` 0..d−1; `L[d−1]` only for bond `d` | – | frame for bonds 0..d−1; **bond `d` needs G** (no probe row consumes it) |
| `nu` | right | `R` d−1..0; `R[0]` only for bond 0 | – | frame for bonds 1..d; **bond 0 needs Hc[0]** (no row of any kind consumes it) |
| `nu_L` | right | `L` every site, `L[d−1]` at every bond 0..d−1 | – | G |
| `eta` | site | `U` 0..d−1 | `mu` 0..d−1, `nu` 1..d | frame |
| `eta_D` | site | `L` 0..d−1 | `mu` 0..d−1, `nu_L` 1..d | G |
| `z` (route 1) | site | `Vc` | (eta) | frame + Tucker centers |
| `z` (route 2) | site | `D` | (eta_D) | G (on a manifold call: dead once both routes need `centers`, §6) |
| `r`, `f`, `r_block_sumsq`, `w_tilde` | whole | – | – | via z (or held) |
| `xi_tilde` | site | `D` | – | via z |
| `mu_tilde` | left | `L` 0..d−1 (`L[d−1]` only for bond d) | `mu` 0..d−1 | frame for 0..d−1; bond `d` needs G and is consumed by nobody; via z |
| `nu_tilde` | right | `R` (`R[0]` only for bond 0) | `nu` 1..d | frame for 1..d; bond 0 consumed by nobody; via z |
| `eta_tilde`, `_eta_tilde_top` | site | `U` | `mu`, `mu_tilde` 0..d−1; `nu`, `nu_tilde` 1..d | frame; via z |
| `nu_L_tilde` | right | `L` (all) | `nu_L` 1..d | G |
| `eta_D_tilde`, `_eta_D_tilde_top` | site | `L` | `mu`, `mu_tilde` 0..d−1; `nu_L`, `nu_L_tilde` 1..d | G |
| `V_tilde`, `H_tilde` (manifold routes) | site | – | `mu`, `mu_tilde` 0..d−1; `nu`, `nu_tilde` 1..d | frame; via z |
| `V_tilde`, `H_tilde` (`_corewise` routes) | site | – | `nu_L`, `nu_L_tilde` | corewise only |
| `g` | whole | – | – | frame; via z |
| `xi_U_dot` | site | (V) | – | frame |
| `mu_R_dot` | left | `R` 0..d−1, **`R[0]` × 0**; `U` 0..d−1 | `mu` 0..d−1 | frame |
| `_frame.nu_L_dot` | right | `L` d−1..0, **`L[d−1]` × 0**; `U` | `nu` 1..d | frame (all bonds 0..d, measured) |
| `_frame.eta_D_dot` | site | `R` (**site 0 × `mu_R_dot[0] = 0`**), `L` (**site d−1 × `nu_L_dot[d] = 0`**) | `mu_R_dot`, `mu` 0..d−1; `_frame.nu_L_dot`, `nu` 1..d | frame |
| `xi_dot` | site | (D_dot) | – | frame (but see the raw family below) |
| `mu_dot` | left | `L` twice, all sites | `mu` 0..d−1 | G (probe consumes 0..d−1 only; apply's raw `Jp` reads bond d) |
| `_raw.nu_L_dot`, `_raw.eta_D_dot` | right / site | `L` all | `nu_L`, `mu_dot`, … | G |
| `nu_L_dot`, `eta_D_dot` (route rows) | whole | – | all bonds of the chosen private node | as their route |
| `Jp` (frame route) | site | `D` | (`_frame.eta_D_dot`, `eta`) | frame |
| `Jp` (raw route) | site | `D` | (`_raw.eta_D_dot`, `eta_D`) | G |
| `Jp_norm_sq` | whole | – | – | as `Jp` |
| `xi_tilde_dot` … `Kp` (8 curvature rows) | | `L` all | `mu_tilde`, `mu_dot`, `mu` 0..d−1; `nu_L*` 1..d | G (and via z unless `w_tilde` held) |
| `JtJp_seed` | whole | – | – | as `Jp` (or held) |
| `_Jp.xi_tilde` | site | `D` | – | frame |
| `_Jp.mu_tilde` | left | `L` (`L[d−1]` only for bond d) | `mu` 0..d−1 | frame; bond d consumed by nobody |
| `_Jp.nu_tilde` | right | `R` (`R[0]` only for bond 0) | `nu` 1..d | frame; bond 0 consumed by nobody |
| `_Jp.eta_tilde_top`, `_Jp.V_tilde`, `_Jp.H_tilde`, `JtJp` | | `U` | `_Jp.mu_tilde`, `mu` 0..d−1; `_Jp.nu_tilde`, `nu` 1..d | frame |

### 1.2 The apply kind's own rows (`sampling_variables.py:162-191`); entries is the same after `_entries`

| Row | Reads | Under the design needs |
|---|---|---|
| `z` | `close_step(mu)`: **`mu` at bond `d`** | G (only `Hc[d−1]` beyond the frame) |
| `nu_tilde` | `R`, `xi`, start `w_tilde` | frame for 1..d (bond 0: Hc[0], unconsumed); via z |
| `eta_tilde`, `_eta_tilde_top`, `V_tilde`, `H_tilde` (manifold) | `mu`, `U`, `nu_tilde` | frame; via z |
| `nu_L_tilde`, `eta_D_tilde`, `_eta_D_tilde_top` | `L` all | G |
| `Jp` (frame) | `close_step(mu_R_dot)`: **`mu_R_dot` at bond `d`** | frame (reads `R[d−1]`, a genuine right core) |
| `Jp` (raw) | `close_step(mu_dot)`: `mu_dot` at bond `d` | G |
| curvature rows | `L` all | G |
| `_Jp.nu_tilde`, `_Jp.eta_tilde_top` (`_Jp.eta_tilde` for entries), `_Jp.V_tilde`, `_Jp.H_tilde`, `JtJp` | `R`, `U`, `mu`, start `JtJp_seed` | frame |

The apply kind reads `nu` only through the shared frame-dot rows (`_frame.nu_L_dot`, `_frame.eta_D_dot`), at bonds
1..d.

### 1.3 The bond questions, answered

| Question | Answer |
|---|---|
| Is `nu` at bond 0 consumed? | **No row of any kind consumes it.** Confirmed by both scripts: perturbing `R[0]` changes only `nu[0]` and `nu_tilde[0]` among the public outputs, in all three kinds. Every reader of `nu`, `nu_tilde` and `_Jp.nu_tilde` reads bonds 1..d (`_BOND_OFFSET['nu'] = 1`). Only a user who wants or holds `nu` sees bond 0. |
| Bonds of `mu` consumed | 0..d−1 by every manifold row (19 readers in probe), plus **bond `d` by the apply and entries kinds' `z` only** (`close_step`, `sampling_steps.py:943-955`). No probe row reads `mu[d]`. |
| Is `mu` at bond `d` consumed by a manifold row other than apply's `z` and `Jp`? | No, and the apply kind's `Jp` does not read `mu`: it reads `mu_R_dot[d]` (frame route) or `mu_dot[d]` (raw route). `mu[d]` is read by `z` of apply and entries, and by nothing else. |
| `mu_R_dot` | bonds 0..d−1 by `_frame.eta_D_dot`; bond `d` by apply's and entries' frame `Jp`. All bonds 0..d are frame quantities (measured: no carrier dependence). |
| `nu_L` (the `nu_L` row) | bonds 1..d by every reader; bond 0 is public only. Every bond 0..d−1 reads `L[d−1]`, so the whole variable belongs to the base point. |
| `_frame.nu_L_dot` | bonds 1..d by `_frame.eta_D_dot`; all bonds through the public `nu_L_dot`. All bonds are frame quantities. |
| `mu_tilde`, `_Jp.mu_tilde` | 0..d−1 only; bond `d` is consumed by nobody (and `mu_tilde` is a zero name for apply). |

---

## 2. The store names

Today the store `L` (length `d`, carrier included) is two things: the frame's left cores, read by `mu`, `mu_tilde`,
`_frame.nu_L_dot` and `_frame.eta_D_dot`; and the base point's TT cores, read by `nu_L`, `eta_D`, the `nu_L`/`eta_D`
tilde rows and every raw and curvature row. It coincides with the first use only because `L[d−1]` there is
multiplied by zero or feeds a bond nobody consumes.

**What the engine should bind**, in each slice:

| | Slice 1 (adapter, §5) | Slice 2 (shortened sweeps) |
|---|---|---|
| `D`, `U` | the frame's (`d`) | the same |
| `L` | internal, length `d`: the frame's `d − 1` left cores followed by `Hc[d−1]` (a zero core without centers). With centers this **is the base point's TT cores**. | the frame's `d − 1` left cores (sites 0..d−2) |
| `R` | internal, length `d`: `Hc[0]` (a zero core without centers) followed by the frame's `d − 1` right cores. With centers this is the right-canonical point's TT cores. | the frame's `d − 1` right cores (sites 1..d−1) |
| base point's TT cores | `L` itself | **a new store**, length `d`, formed at entry from `L` and `Hc[d−1]` |
| `Vc` | `centers[0]` | the same |

In slice 1 no row changes its `reads`. In slice 2 these rows switch from `L` to the new store: `nu_L`, `eta_D`,
`nu_L_tilde`, `eta_D_tilde`, `_eta_D_tilde_top` (probe's and apply's), `mu_dot` (both reads), `_raw.nu_L_dot`,
`_raw.eta_D_dot`, `mu_tilde_dot`, `nu_L_tilde_dot` (probe's and apply's), `eta_D_tilde_dot` (both kinds),
`_eta_D_tilde_dot_top` (both kinds), and the two `_corewise` block routes through their reads. That is about 20 rows.
`mu`, `mu_tilde`, `_Jp.mu_tilde`, `_frame.nu_L_dot` and `_frame.eta_D_dot` keep `L`.

**Candidates for the new store name (slice 2 only; not picked):**

- `G`: the point's TT cores, the library's letter for them (CLAUDE.md "Core names"). The cost: today a corewise point
  binds `L = G` (`sampling_variables.py:127`, `2310`), so its binding would become `G = G`, with `L` being `G[:d−1]`
  (see §5, slice 2, item 7).
- `Lc` ("the left cores and the center"): says how it is made; a two-letter store name is new to the engine.
- `X` (the point): collides with `X*` in the type column.
- `P`: collides with the jet group letter of every `contract` string.

I lean `G`. It is the maintainer's naming call.

**What "the base point is `(D, L)`" becomes.** It appears in `docs/sampling_variables.md:38`, the module docstring
(`sampling_variables.py:105, 2161`) and the reference (`sampling_definitions.py:29, 136, 642-644`).

- In slice 1 (adapter, the engine's own internal stores): *"The base point is `(D, L)`, where the engine's `L` is the
  frame's `d − 1` left cores followed by the last TT center `Hc[d−1]`: every TT core is a left core of the frame but
  the last, which is the point's center there."*
- For users, who now hold a frame whose `L` has `d − 1` cores: *"The base point's TT cores are `L[0], …, L[d−2],
  Hc[d−1]`."*
- In slice 2: *"The base point is `(D, G)`, `G = L + (Hc[d−1],)`."*

The basis names (`nu_L`, `eta_D`) stay right in all cases: the base point's left-canonical cores carry the `L` basis
on every internal bond, and the boundary bonds have size 1.

---

## 3. The sweeps and site maps; every place that assumes four stores of `d`

How each driver would handle stores of length `d − 1` (slice 2) next to stores of length `d`:

| Mechanism | Today (`sampling_variables.py`) | With `L`, `R` of `d − 1` |
|---|---|---|
| `'left'` sweep | `xscan` over `per_site` (all reads, sites 0..d−1), start at bond 0, `_with_end` prepends it: `d + 1` bonds (1555-1557) | Through `L` (sites 0..d−2), `mu`: `d − 1` steps, bonds 0..d−1. `per_site` must be trimmed to sites 0..d−2, or ragged `xscan` truncates by luck (it reads the length off `xs[0]`). Through `R` (sites 1..d−1), `mu_R_dot`: needs `d` steps but has `d − 1` cores, and the site-0 step has no `R` (its carry is zero). It needs a zero core at site 0 or a split first step. |
| `'right'` sweep | reverses every per-site read (1558), appends the start (1559) | Through `R`, `nu`/`nu_tilde`: `d − 1` steps, bonds 1..d (index `j` is bond `j + 1`). Through `L`, `_frame.nu_L_dot`: needs `d` steps; the site `d−1` step has no `L` (zero carry). |
| `'site'` map | `xmap` over `per_site` of `d` sites (1538-1540) | `_frame.eta_D_dot` reads `R` and `L` at all `d` sites: the end-site reads are × 0, but the zip needs equal lengths. On ragged, `ragged_map` would silently use `len(xs[0])` (`common.py:240`). |
| `_BOND_OFFSET = {'mu': 0, 'nu': 1}` (776) and `_at_sites` (1515-1520), `value[offset:offset+d]` | per letter | Wrong for `nu` and `nu_tilde` stored as bonds 1..d (the offset becomes 0) but right for `nu_L` (bonds 0..d). The offset must become per variable (first bond), not per letter. |
| start size (1543) | `store[0].shape[-3]` (left) or `store[-1].shape[-1]` (right): "the store's end bond" | Through `R` going left, `R[0]` is the site-1 core, whose left bond is bond 1, not 0. Through `L` going right, `L[-1]` is the site-`d−2` core, whose right bond is `d − 1`. Both are **wrong sizes**. On a manifold call the boundary is 1 (SPEC §2, D). For `d = 1`, `store[0]` is an IndexError. |
| start stacks (1547) | `store[0].shape[:-3]` | the same IndexError for `d = 1` (empty `L`, `R`) |
| start mask, uniform (1552) | first or last row of the bond family | Right if `_families` builds full `(d + 1)`-row families with the boundary rows (§7). |
| `_with_end` (1506-1512) | prepend or append one start | as today, but the resulting length is per variable |

**Every place that assumes the stores have `d` cores** (all `sampling_variables.py` unless named):

- `_bonds` 1120-1122: `tt[-1]` plus each core's left bond. It assumes the store covers sites 0..d−1. With `R` of
  `d − 1` it yields bonds 1..d indexed as 0..d−1: **an off-by-one in every size check.**
- `_read_setting` 1200-1201 (`U, R = stores.get('U', L), stores.get('R', L)`); 1210-1212 (uniform sizes `*d + (…)`);
  1219-1220 (`rL=_bonds(L), rR=_bonds(R)`).
- `_check_stacks` 1269-1285: uniform `shape[0] != setting.d` for every store, so `L_sc`/`R_sc` of `d − 1` slices
  raise. Ragged: per core, no count. 1289-1291 `trailing`: `sizes['rR'][i + 1]` (H), `sizes['rL'][i + 1]` (L_dot).
- `_shape` 1386-1391 (`sizes['rR'][i + 1]`, `sizes['rL'][i + 1]`, `sizes[size][i]` over bonds 0..d).
- `_count` 1394-1396 (`'bond'` gives `d + 1`); `_expected` 1409-1411.
- `_at_sites` 1515-1520; `_run` 1537-1559 (above).
- `_families` 1612-1622 (left and right masks taken as `(d + 1)`-row bond families); `_masked` 1640 (`mask[:-1]`,
  `mask[1:]`); `_UNIFORM_MASKS` 1595-1597 (`'lo'`/`'hi'` for `U`, `L`, `L_dot`, `R`, `H`).
- `sampling_variables` 2310 (`dict(zip(('D','U','L','R'), frame))`); 2311 (`d = len(frame[0])`, from `D`: fine).
- `HeldVariables` field comments 1003-1043 (`len=d+1` for every bond variable).
- `frame_shape`, `frame_stack_shape`, `frame_padded_width` read `frame[0]` only: fine.
  `_require_uniform_engine_arguments` 2064-2065 reads padded widths: fine.
- `sampling_steps.close_step` 955 (`bonds[-1]` is bond `d`).
- Docs: `docs/sampling_variables.md:29-36` ("four stores of `d` cores each"), `:72` (bond index `0 .. d`), `:125`
  (the example's printed shapes); module docstring 223-280 ("A bond index runs over `0 .. d`").

---

## 4. Indexing hazards (the brief's item 3)

Each line: `file:line`, what the index means today, and what it must become. **36 sites** in library code and **5 in
`tests/test_sampling_typed.py`**. The silent ones are marked ⚠.

| # | Site | Today | Must become |
|---|---|---|---|
| 1 | `sampling_variables.py:1122` `_bonds` | left bond of each core + right bond of `tt[-1]`: bonds 0..d | per store: `L` gives bonds 0..d−1 (bond d is the boundary, 1); `R` gives bonds 1..d (bond 0 is the boundary). Build full `(d+1)` tuples with boundary 1. ⚠ |
| 2 | `:1219` `rR=_bonds(R)` | bonds 0..d of the R basis | `(1,) + tuple(R[e].shape[-3]) + (R[-1].shape[-1],)` or equivalent ⚠ |
| 3 | `:1201` `stores.get('R', L)` | corewise: `R` is `L` | unchanged in slice 1; slice 2 needs the corewise binding of §5 item 7 |
| 4 | `:1210-1211` uniform `(shape[-3],)*d + (shape[-1],)` | `d + 1` padded widths | the same widths (uniform pads all bonds alike); keep `d` from `D` |
| 5 | `:1276` uniform `shape[0] != setting.d` | every supercore has `d` slices | `L`, `R`: `d − 1` |
| 6 | `:1289` `trailing['H']` `sizes['rR'][i + 1]` | H's right bond | the same, given full bond tuples (item 2) ⚠ if item 2 is not done |
| 7 | `:1291` `trailing['L_dot']` `sizes['rL'][i + 1]` | L_dot has `L`'s shape incl. the carrier | the base point's shapes: `rL` full tuple with boundary at `d` |
| 8 | `:1387-1388` `_shape` blocks `sizes['rR'][i+1]`, `sizes['rL'][i+1]` | H, H_tilde_dot shapes | as 6, 7 |
| 9 | `:1391` `sizes[size][i]` | a bond variable at bond `i`, `i = 0..d` | for `nu`, `nu_tilde` in slice 2: index `j` is bond `j + 1` ⚠ |
| 10 | `:1396` `_count` | `d + 1` for any bond variable | per variable (slice 2) |
| 11 | `:776` `_BOND_OFFSET` | per letter | per variable's first bond (slice 2) |
| 12 | `:1519` `_at_sites` `value[offset:offset+d]` | `nu[1:d+1]` | slice 2: `nu[0:d]` for the frame family, `nu_L[1:d+1]` for the base point's ⚠ |
| 13 | `:1537` `per_site` zipped with the swept store | `d` sites against `d` cores | trimmed to the store's sites (`L`: 0..d−2; `R`: 1..d−1). **Ragged `xscan`/`xmap` truncate to `len(xs[0])` silently** (`common.py:172, 240`) ⚠⚠ |
| 14 | `:1541` `store = args[0]` | the first read is the swept store, covering all sites | `mu_R_dot`, `_frame.nu_L_dot` sweep `d` sites with `d − 1` cores |
| 15 | `:1543` `store[0].shape[-3]`, `store[-1].shape[-1]` | the end bond | boundary 1 (ragged manifold); `R[0]` and `L[-1]` are interior cores ⚠ |
| 16 | `:1547` `store[0].shape[:-3]` | C | from `D[0]`; `d = 1` gives an empty store |
| 17 | `:1552` `masks[family][0 or -1]` | the end bond's mask row | the boundary row: one real slot, the first (built in `_families`) |
| 18 | `:1558-1559` `arg[::-1]`, `bonds[::-1]` | sites d−1..0 | with `R` at sites 1..d−1, reversing `R` and the `d`-site reads pairs them correctly only after trimming ⚠ |
| 19 | `:1595-1597` `'lo'`/`'hi'` for `L`, `L_dot`, `R` | `mask[:-1]` = bonds 0..d−1, `mask[1:]` = bonds 1..d | `L`: lo = bonds 0..d−2, hi = 1..d−1. `R`: lo = 1..d−1, hi = 2..d (per-store site ranges) |
| 20 | `:1640` `_masked` `mask[:-1]` / `mask[1:]` | as 19 | as 19 |
| 21 | `:1616-1622` `_families` | left and right families `(d + 1)` rows | build `[boundary] + rows + [boundary]` from `(d − 1)`-row masks |
| 22 | `:1604-1607` `_SIZE_MASKS['rL']`, `['rR']` | the whole family for a `(d + 1)`-array bond variable | slice 2: the rows of the variable's own bond range |
| 23 | `:1003-1043` `HeldVariables` comments | `len=d+1` | slice 2: `mu`, `nu`, `mu_tilde`, `nu_tilde`: `len=d` |
| 24 | `:2310` the store binding | four stores of `d` | the adapter (slice 1) |
| 25 | `sampling_steps.py:955` `bonds[-1]` | bond `d` | slice 2: `z` of apply/entries no longer has `mu[d]` |
| 26 | `sampling_definitions.py:279` `D, U, L, R = …` | four lists of `d` | site-indexed views (`R` index `e` is site `e + 1`) |
| 27 | `:470-489` `_subnetwork` `d = len(tt)`, `tt[0]`, `tt[d − 1]` (end ones) | a full chain | given a `d − 1` list it misreads `d` and closes the wrong bond with ones ⚠ |
| 28 | `:502`, `:517` `_left_side`/`_right_side` `tt[0].shape[0]`, `tt[d−1].shape[2]`, `range(i, d)` | site-indexed full chains | given new `R`, `_right_side(S.R, …, i)` contracts `R` cores at shifted sites ⚠ |
| 29 | `:551` `_tensor` `tt[0]`, `tt[d − 1]` | full chain | the base point's `G` |
| 30 | `:568-570` `_bond_size` `tt[i].shape[0] if i < len(tt) else tt[-1].shape[2]` | the bond size in a store's basis | with `L` of `d − 1`, bond `d` gives `rL_{d−1}` instead of 1; with `R`, every bond is off by one ⚠ |
| 31 | `:588`, `:590` `S.L[:j] + [H[j]] + S.R[j + 1:]` | `R` cores at sites `j+1..` | **`S.R[j:]`** ⚠ |
| 32 | `:605`, `:607` `_swap(S.L, j, L_dot[j])`, `S.L` | the base point | `G` |
| 33 | `:875-879` `_jacobian_transpose` `S.R[i + 1:]`; H basis shape `(S.L[i].shape[0], S.D[i].shape[0], S.R[i].shape[2])` | site `i`'s bonds | `S.R[i:]`; the shape from the coordinate shapes. **`S.R[0].shape[2]` is then bond 2's size for site 0** ⚠, and `S.L[d−1]` is an IndexError |
| 34 | `:676`, `:923-925`, `:947`, `:957` `S.L` as the point | the base point | `G` |
| 35 | `:1259`, `:1309`, `:1360`, `:1410`, `:1462`, `:1581`, `:1690`, `:1890`, `:2027-2030`, `:2114-2117`, `:2180`, `:2247-2250`, `:2317`, `:2463`, `:2539` | the store reads and `range(S.d + 1)` of each definition | per §9 |
| 36 | `utv_sampling.py:97` → `ufv_masking.ufv_variation_masks_over_stack` (`frame_left[:-1]`, `frame_right[1:]`) | the shifted variation masks | leaves with `UT3VariationsMasks` (§8) |
| T1 | `tests/test_sampling_typed.py:565` `('L', L, range(d − 1)), ('R', R, range(1, d))` | skips the carriers | `range(d − 1)` for both ⚠ (`R[d−1]` IndexError; `R[1..d−2]` wrong cores) |
| T2 | `:579` `['L'] * d` | the base point network | `['L'] * (d − 1) + ['H']`: the last center sits in the last hole. It is the `j = d − 1` term already yielded at 581, so the line can go. |
| T3 | `:641` `moved_store` `enumerate(store)` as the site | index is the site | `R`'s index `e` is site `e + 1` ⚠ |
| T4 | `:663-669` a four-store frame of `d`; `L_dot` shaped like `frame[2]` | the carrier included | frame of `d − 1`; `L_dot` and the corewise point shaped like `G`; centers moved by the law (`Hc` as `H`) |
| T5 | `:680` corewise point `(frame[0], frame[2])` | `(D, L)` of `d` | a separate point or `(D, G)` |

---

## 5. A staged route

### Slice 1: the adapter

At the entry of `sampling_variables` (after `_closure_facts`, before `_read_setting`), on a manifold call:

```
L_int = L + (Hc[d−1] if centers else zeros((rL_{d−1}, nD_{d−1}, 1)),)
R_int = (Hc[0] if centers else zeros((1, nD_0, rR_1)),) + R
```

bound as the stores `L` and `R`. On the uniform layout the same, by concatenation along the leading axis, with one
detail. `Hc[d−1]`'s right bond is padded to `rR_pad`, while the `L` supercore's right bond is padded to `rL_pad`. So
the slot is filled with `Hc[d−1][..., :1]` re-padded to `rL_pad`. Likewise `Hc[0][:1]` is re-padded to `rR_pad` on
its left bond. This is exact by the rule "a boundary bond is a padded axis with exactly one real slot, the first (D)".
`_families` builds `(d + 1)`-row left and right families from the `(d − 1)`-row masks plus a boundary row
`[1, 0, …, 0]`. After that the graph, the steps, `_SHAPES`, `_BOND_OFFSET`, the masks tables and `HeldVariables` are
untouched.

**It works.** With centers it is today's computation bitwise (the carriers equal `Hc[d−1]` and `Hc[0]`, measured).
Without centers the frame-only rows are bitwise unchanged (`adapter.py`: 11 outputs, three kinds).

**What it needs besides the adapter:**

- `'centers'` in the `needs` of the rows that read the point: `nu_L`, `eta_D`, `nu_L_tilde`, `eta_D_tilde`,
  `_eta_D_tilde_top` (both kinds), `z` route 2, apply's `z`, and every `core_directions` row on a manifold call
  (simplest: `_COR` becomes `{'core_directions', 'centers'}`). On a corewise call `'centers'` is put in `present`
  (the point is its own), or stripped by the corewise derivation.
- **A refusal for the four end-bond variables.** Without centers, `mu`, `nu`, `mu_tilde`, `nu_tilde` would carry a
  zero at bond `d` (or 0), a silent wrong value. So wanting one of them on a manifold call without centers raises,
  naming the bond. Inside the closure they run, since nothing consumes those bonds. In practice `mu_tilde` and
  `nu_tilde` arise only via `w_tilde`, hence with centers, unless `w_tilde` is held.
- A test in the suite that frame-only outputs do not depend on the two end slots (the `adapter.py` check). It guards
  against a future row that reads them non-trivially.

**What it computes needlessly:** one sweep step at the far end of `mu`, `nu`, `mu_tilde`, `nu_tilde`, `_Jp.mu_tilde`
and `_Jp.nu_tilde` (`1/d` of each), and one zero-times term at one site of `mu_R_dot`, `_frame.nu_L_dot` and
`_frame.eta_D_dot`. On the uniform layout it also copies `L_sc` and `R_sc` once per call (in the CG loop, once per
matvec: O(frame size), not W-scaled), and builds the mask families on the host (cacheable).

### Slice 2: shortened sweeps (what changes)

1. The store binding of §2 (the new store, about 20 rows' `reads`).
2. `_SHAPES` gets a per-variable bond range. `mu`, `mu_tilde`, `_Jp.mu_tilde` cover bonds 0..d−1. `nu`, `nu_tilde`,
   `_Jp.nu_tilde` and apply's `nu_tilde` cover bonds 1..d. The rest stay 0..d. This changes `_count`, `_at_sites`,
   `_BOND_OFFSET` (per variable), `_expected`, `_mask_variable`/`_SIZE_MASKS`, the `HeldVariables` comments, the docs
   page's index rule, and the public types of four variables.
3. Per-store site ranges (`L`: 0..d−2; `R`: 1..d−1; everything else 0..d−1). The `'left'`/`'right'` drivers take
   their step count from the store and trim `per_site`. The start size becomes the boundary rule (1 on a manifold
   call; the store's end bond on a corewise point, which keeps its tails).
4. `mu_R_dot`, `_frame.nu_L_dot`, `_frame.eta_D_dot`: the missing end core. Either a zero core at entry (the same
   assembly as slice 1, but always zero, defined as "the term through a core the frame does not have is zero"), or a
   split first step: a private site-0 node as the sweep's start, which in turn needs `mu_R_dot[0] = 0` prepended and
   `_frame.eta_D_dot`'s end-site terms dropped. The zero core is smaller.
5. Apply's and entries' `z`: a new route, `z = Σ mu_term(mu[d−1], G[d−1], xi[d−1])`: a whole step reading the last
   core of the new store, or a private node `_mu_end`. A second full sweep through `G` would also do, but it
   doubles the left sweep of every apply `f`.
6. Masks: per-store `'lo'`/`'hi'` from the site ranges (§4 #19).
7. The corewise point: either bind `L = G[:d−1]` (so `mu` has `d` entries on both call types and apply's `z` takes
   the new route there too), or let corewise `mu` read `G` (`d + 1` entries on corewise, `d` on manifold: one name,
   two shapes by call type). I recommend the first.
8. `_check_stacks`, `_read_setting` (§4 #1-8).

**My reading for the maintainer:** in the engine the shortened stores do *not* simplify. They bring in per-store site
ranges, per-variable bond ranges and a special end core for the frame-dot sweeps: the "scans that start or stop
early" he expected to remove, moved into the engine. Slice 1 keeps the engine on full chains, which is mathematically
"the engine samples the point's network: `L` is its left-canonical TT cores and `R` its right-canonical ones". The
cost is two placeholder slots without centers and the four-variable refusal. I recommend slice 1, then deciding slice
2 as its own question (see Gap G1).

---

## 6. `centers=` replacing `Vc=`

| Item | Today | Under the design |
|---|---|---|
| `needs` fact `'Vc'` (`_PROBE_Z_ROWS` 460) | the probe `z` route 1 | `'centers'`; the row still reads `Vc` (bound to `centers[0]`) |
| `z` route 2 (461) | `_NONE`: through `eta_D`, reading the carrier | needs `'centers'`. **On a manifold call it is then never taken**: route 1's needs are a subset of route 2's, so route 1 always wins. Route 2 remains for the corewise graph (route 1 is dropped there because it reads `Vc`). |
| apply / entries `z` (532) | `_NONE` | needs `'centers'` |
| the point rows | none | `'centers'` (§5) |
| `_ARGUMENTS` (762) | contains `'Vc'` | `'Vc'` stays as the bound name; `centers` is the argument |
| `_COREWISE_DROP` (696) | `'Vc'` | unchanged; a corewise call given `centers=` raises, as `variations=` does today (1730-1732) |
| `_DIRECTION_MASKS` (772) | `'Vc': 'variations'` | **dead today**: defined, never read. Noticed, left alone. |
| `_UNIFORM_MASKS['Vc']` (1598) | `('up', N)` | unchanged; `Hc`'s used slices are masked like `H` |
| `_CORE_LEGS.update(Vc=…)` (870) | V's legs | add `Hc = H`'s legs |
| `_check_stacks(…, Vc, …)` (1247, 1271-1272, 1293) | `C` and core sizes of `Vc` | of `Vc` and the two used `Hc` slices (their boundary legs of size 1) |
| `_require_uniform_engine_arguments(Vc=)` (2030, 2077-2078) | `Vc` one supercore | both centers supercores |
| `_closure_facts(…, Vc, …)` (1710, 1741) | presence of `Vc` | presence of `centers` |
| `computed_names(…, Vc=)` (1847) | presence | `centers=`. **Its doctest changes**: `computed_names('probe', frame, ww, ('f',), y=y)` without centers raises; with centers the line-search set is `{eta, f, mu, nu, r, xi, z}` (the Vc route), not `{eta_D, f, mu, nu_L, r, xi, z}` (1879-1883). |
| `use_jax` tree (2353), `inputs` dict (2358) | `Vc` | `centers` (or the bound `Vc`, `L`, `R`) |
| held variables | no centers involvement | none. `HeldVariables` is unaffected in slice 1. |
| SPEC §5's list "`z` without the Tucker centers" | | read it as: **every** probe `z`/`r`/`f`/`g`/tilde row needs `centers` (or held `z`/`r`/`w_tilde`), since `Vc` is now part of `centers` |
| callers | `fitting.py:655,686` (oracle `query(Vc=)`); `backend/optimization/optimizers.py:370,378,387,392,401,406,426,563,565,1879`; `optimizer_display.py:650-657` | `centers=` (other lanes) |

---

## 7. The uniform layout

| Item | Today | Under the design |
|---|---|---|
| frame `.data` | `(D_sc, U_sc, L_sc, R_sc, shape, masks)`; `L_sc`, `R_sc` `d` slices; left and right masks `(d + 1)` rows | six elements still, so `frame_form` (1901-1956) is unchanged; `L_sc`, `R_sc` `d − 1` slices; masks `(d − 1)` rows; boundary unstored |
| `_families` (1612-1622) | the four families as stored | build full families: `left_full = [b] + left + [b]`, `right_full` likewise, with `b` one real slot, the first, of the padded width, broadcast over `C`. With that, `'lo'`/`'hi'`, `_SIZE_MASKS` and the start masks are unchanged in slice 1. For `d = 1`, `left` has 0 rows and the family is two boundary rows. |
| `_UNIFORM_MASKS` `'lo'`/`'hi'` (1593-1601) | `lo = family[:-1]`, `hi = family[1:]` | slice 1: unchanged (internal stores of `d`). Slice 2: per-store site ranges (§4 #19). |
| start values (1551-1553) | "ones on the real slots of their end bond": the family's row 0 or `d` | the boundary row; unchanged with full families |
| `_mask_variable` (1650-1669) | by the variable's table entry | slice 1 unchanged; slice 2 the bond range per variable |
| the adapter's `Hc` slots | – | re-pad `Hc[d−1][..., :1]` to `rL_pad` and `Hc[0][:1]` to `rR_pad` (§5). This relies on the one-real-slot rule for the centers' boundary. Squash-always (SPEC §4) guarantees it; nothing structural checks it. |
| `_check_stacks` uniform (1274-1280) | every supercore `(d,)+C+…` | `L`, `R`: `d − 1` (slice 2; in slice 1 the internal stores have `d`) |
| corewise uniform point `(B, G, shape, masks)` (1619-1620) | point masks, with tails | unchanged |

---

## 8. The entries

| Function | Signature today | Under the design |
|---|---|---|
| `t3_probe`, `t3_apply`, `t3_entries`, `ut3_probe`, `ut3_apply`, `ut3_entries`, `ut3_full_sum`, `t3_*_ambient_transpose`, `dense_*` | point or no frame | **same** |
| `t3_{probe,apply,entries}_corewise_{tangent,transpose,hessian}`, `ut3_*` twins | point `(B, G)` and raw tuples | **same** (backend; the classes are a frontend matter, §11) |
| `tv_probe(frame, variations, ww, order)` (`probing.py:92`), `tv_apply` (`apply.py:141`), `tv_entries` (`entries.py:151`) | `frame` four stores of `d` | **inside**: the frame has `d − 1` left and right cores; no centers (`Jp` frame route only). Signature comments: `# (D, U, L, R): L, R len=d−1`. Doctests: `frame, variations = t3_orthogonal_representations(x)` labels the centers "a direction"; the second output becomes `centers`. |
| `tv_probe_transpose(frame, ww, c, …)` (`probing.py:129`), `tv_apply_transpose` (`apply.py:174`), `tv_entries_transpose` (`entries.py:186`) | `(V_tilde, H_tilde)` raw blocks | **inside** (as above). Return comment: "a cotangent's coordinates" (X*). |
| `utv_probe`, `utv_apply`, `utv_entries` (`utv_sampling.py:39, 56, 72`) | `variations` is `UT3Variations.data`, reads `[:2]` | **signature**: `coordinates: (V_sc, H_sc)`, a plain supercore pair (SPEC §6) |
| `utv_*_transpose` (`utv_sampling.py:114, 134, 154`) | return `UT3Variations.data` `(V, H, shape, masks)` | **signature**: return `(V_tilde, H_tilde)`. The engine already masks the blocks on exit with the frame's families (`_mask_variable` → `_SIZE_MASKS['V'/'H']`), so the re-mask is a no-op; that is why `_remasked_transpose_output` says "unchanged bit for bit". |
| `_gauge_masks_over_Knew`, `_remasked_transpose_output` (`utv_sampling.py:88, 101`) | attach `UT3VariationsMasks` | **leave** (§9 reason: meaningless once `UT3VariationsMasks` goes) |

---

## 9. The dense reference (`backend/reference/sampling_definitions.py`)

Under the design it takes what the engine takes: `frame` with `d − 1` left and right cores, plus a keyword
`centers=None` on every public function (about 40), needed where the definition reads the point. The SPEC says "the
same arguments".

**`_setting` (253-323)** holds site-indexed views: `L` for sites 0..d−2, `R` for sites 1..d−1 (index `e` is site
`e + 1`), and `G = L + [Hc[d−1]]` when centers are given. Its refusal "a frame is the four stores" (276-278) and the
corewise note "(B, G) is the frame (B, G, G, G)" (97-98) change. With the new indexing the corewise frame is
`(B, G, G[:d−1], G[1:])`, and the point needs `centers` to give `G` back. Simpler: **let the reference take
`(B, G)` directly**, as the engine does (Gap G9).

**Bodies that change** (the store each reads):

| Definition | Today reads | Becomes |
|---|---|---|
| `_frame_form` 577-591, `_jacobian_transpose` 862-888, `eta` 1360, `eta_tilde` 2180 | `L[:j] + [·] + R[j+1:]` | `L[:j] + [·] + R[j:]`; H-basis shape from the coordinate shapes (§4 #31, #33) |
| `_raw_form` 594-608, `_z` 674-679, `_Kp_by_*` 901-965, `nu_L` 1410, `eta_D` 1462, `mu_dot` 1890, `nu_L_tilde` 2247-2250, `eta_D_tilde` 2317, `mu_tilde_dot` 2463, `nu_L_tilde_dot` 2539, `eta_D_tilde_dot`, `V_tilde_dot`, `H_tilde_dot`, `Kp`, `z`, `r`, `f`, `r_block_sumsq`, `g`, `w_tilde` | `S.L` as the point | `S.G`; needs `centers` (`_need`) |
| `mu` 1259, `mu_tilde` 2027-2030 | `_left_side(S.L, …, i)`, `i = 0..d` | bonds 0..d−1 from `L` and bond `d` from `G` (needs centers), or bonds 0..d−1 only (slice 2) |
| `nu` 1309, `nu_tilde` 2114-2117 | `_right_side(S.R, …, i)`, `i = 0..d` | a site-indexed chain; bond 0 needs `Hc[0]`, or bonds 1..d only |
| `mu_R_dot` 1581, `nu_L_dot` 1690 | `_bond_size(S.R / S.L, i)` | the boundary rule (§4 #30) |
| `_subnetwork`, `_left_side`, `_right_side`, `_tensor`, `_bond_size` 460-570 | `d = len(tt)` | must be given full site-indexed chains (§4 #27-30) |
| all docstring examples (45 frames built as `L`, `R` of `d` random cores: `frame = (D, U, L, R)` 45 times) | | `L`, `R` of `d − 1`, and centers where needed. Mechanical. |

---

## 10. The legs (`_CORE_LEGS`, `_leg`, `TestTheLegs`, `docs/sampling_variables.md` Types)

| Item | What changes |
|---|---|
| `_CORE_LEGS` (`sampling_variables.py:862-870`) | Nothing for `D`, `U`, `L`, `R`, `V`, `H`: the legs are per site (offsets relative to the site), not per storage index. Add `Hc = H`'s legs. If slice 2 adds the base point store (`G`), it has `L`'s legs. At site `d−1` its right leg is bond `d`, the exterior, which the law and the edge test both leave alone, so that is consistent. |
| `_leg`, `_block_legs`, `_USUAL_BASIS`, `_MODE_SIGNS`, `_MANIFOLD_NAME` | same |
| test 1 (`test_sampling_typed.py:554-572`) | **Simpler**: every core of all four stores is orthonormal, so the docstring's "the last left core and the first right core hold the point and are left out" goes, and the site ranges become `range(d − 1)` for both `L` and `R` (#T1). |
| test 2 (576-609) | the base point network `['L'] * d` (579) becomes `['L'] * (d−1) + ['H']`, already yielded as the `j = d − 1` term |
| test 3 (613-702) | `bases()` unchanged; `moved_store` must map `R`'s index `e` to site `e + 1` (#T3); the fixture frame, `L_dot` and the corewise point per #T4-T5; centers moved as `V` and `H` |
| test 4 (706-717) | unchanged in slice 1; slice 2's new bond-range index kinds need `index_of` extended |
| test 5 / the docs page | The core table (`docs/sampling_variables.md:346-353`) adds `Hc[i]` to the `H[i]` row. Its `R[i]` row means "the right core at site `i`", so the page must say once that the store's index `e` is site `e + 1` (SPEC §2). The sentence "every frame core `M` satisfies `M Mᵀ = I`" (343-344) becomes exceptionless. The frame paragraph (29-49) and "the base point is `(D, L)`" change per §2. |

---

## 11. The tensor class's corewise methods

SPEC §3.6: they take a `T3CorewiseTangent` and return a `T3CorewiseCotangent` (uniform: `UT3CorewiseTangent` /
`UT3CorewiseCotangent`, SPEC §6).

| Method (`tucker_tensor_train.py`) | Before | After |
|---|---|---|
| `probe_corewise_transpose` :3863 | `(ww, c, order=(), sum_over_samples=True) -> Tuple[Tuple, Tuple]  # X*, raw blocks` | `(ww, c, order=(), sum_over_samples=True) -> T3CorewiseCotangent  # stack [W]+[K]+C` |
| `apply_corewise_transpose` :4042 | `(ww, c: NDArray, order, sum_over_samples) -> (tuple, tuple)` | `-> T3CorewiseCotangent` |
| `entries_corewise_transpose` :4103 | `(index, c, sum_over_samples) -> (tuple, tuple)` | `-> T3CorewiseCotangent` |
| `probe_corewise_tangent` :4134 | `(ww, core_directions: Tuple, order) -> Tuple[NDArray, ...]  # Jp` | `(ww, v: T3CorewiseTangent, order) -> Tuple[NDArray, ...]` |
| `apply_corewise_tangent` :4175 | `(ww, core_directions, order) -> NDArray` | `(ww, v: T3CorewiseTangent, order) -> NDArray` |
| `entries_corewise_tangent` :4186 | `(index, core_directions) -> NDArray` | `(index, v: T3CorewiseTangent) -> NDArray` |
| `probe_corewise_hessian` :4199 | `(ww, c, core_directions, order, sum_over_samples) -> (tuple, tuple)` | `(ww, c, v: T3CorewiseTangent, order, sum_over_samples) -> T3CorewiseCotangent` |
| `apply_corewise_hessian` :4248 | the same shape | `-> T3CorewiseCotangent` |
| `entries_corewise_hessian` :4266 | `(index, c, core_directions, sum_over_samples) -> (tuple, tuple)` | `(index, c, v: T3CorewiseTangent, sum_over_samples) -> T3CorewiseCotangent` |
| `_check_core_directions` :73 | refuses anything but a pair of core tuples (and a `TuckerTensorTrain`, the trap) | **inside**: a type check for `T3CorewiseTangent` (or `UT3…`); the trap message stays. Whether raw pairs are still accepted is undecided (Gap G8). |
| **new** `pushforward` | – | `x.pushforward(v: T3CorewiseTangent) -> TuckerTensorTrain  # the sum of the 2d one-core-switched T3s; stack K+C`. Body: `tv_to_t3(t3_corewise_frame(x.data), v.data)`. With the new frame indexing, `t3_corewise_frame((B, G))` is `(B, G, G[:d−1], G[1:])`, and the tangent formula `L[:j] + [dG_j] + R[j:]` is exactly `G` with core `j` switched. Ranks `2r`. |

The uniform twins (`uniform_tucker_tensor_train.py:894, 941, 957, 979, 999, 1022, 1039, 1062, 1077`) are the same
with `UT3CorewiseTangent` / `UT3CorewiseCotangent` (today `Tuple[NDArray, NDArray]` supercores), plus a new
`pushforward → UniformTuckerTensorTrain`. Reach: the corewise methods are exercised in about 20 test files
(`tests/test_tucker_tensor_train.py`, `test_transposes_typed.py`, `test_frontend_sampling.py`, `test_type_laws.py`,
`backend/test_curvature.py`, `oracle_sweeps/o1_*`, …); no library code calls them.

**Tangent sampling methods as callers** (`manifold.py`, `uniform_manifold.py`):

- `T3Tangent.probe` :693, `apply` :836, `entries` :881 are **inside**: they pass `self.coordinates` (plain) in place
  of `self.variations.data`.
- `T3Tangent.probe_transpose` :752, `apply_transpose` :927, `entries_transpose` :973 **move** to
  `T3Frame.probe_transpose(ww, c, order=(), sum_over_samples=True) -> T3Cotangent` (SPEC §3.1).
- The uniform twins at `uniform_manifold.py:557, 593, 619, 645, 696, 717` likewise, to `UT3Frame` and
  `UT3Cotangent`.
- Doctests that build `T3Tangent(frame, variations)` from the orthogonal representation's centers
  (`manifold.py:730-731`, 871, 918) need a real tangent.

---

## 12. The mapping table

`sv` = `backend/sampling/sampling_variables.py`, `st` = `sampling_steps.py`, `ref` =
`backend/reference/sampling_definitions.py`. "S1" and "S2" mean slice 1 and slice 2 of §5. Callers in the engine
module are internal unless named.

### 12.1 `sampling_variables.py`

| today | what it is | fate | under the design | what changes | callers |
|---|---|---|---|---|---|
| `__all__` sv:373 | exports | same | | | |
| `Rule` sv:388 | a row of the graph | same | | | module |
| `_NONE`, `_VAR`, `_COREWISE` sv:398-401 | needs sets | same | | | rows |
| `_COR` sv:400 | needs of raw rows | inside | `{'core_directions', 'centers'}` on manifold | raw rows need the point | rows |
| `_STARTS`, `_HELD_JP`, `_HELD_SEED`, `_WHOSE_C` sv:402-405 | plumbing | same | | | |
| `_PLAIN_ROWS` sv:411 | plain rows | inside | S1: `nu_L`, `eta_D` need `centers`; S2: their reads become the base point store | needs; S2 reads | graph |
| `_RESIDUAL_ROWS` sv:420 | r, f, sums, seed | same | | | graph |
| `_DOT_ROWS` sv:430 | frame and raw dots | inside | raw rows need `centers`; S2: raw rows read the base point store, the frame rows keep `L`/`R` with the end-core rule | | graph |
| `_DOT_SUM_ROWS` sv:454 | `Jp_norm_sq` | same | | | |
| `_PROBE_Z_ROWS` sv:459 | the two `z` routes | inside | needs `'centers'` on both; route 1 reads `Vc` = `centers[0]` | route 2 dead on a manifold call | graph |
| `_PROBE_ADJOINT_ROWS` sv:464 | tilde rows, blocks | inside | `nu_L_tilde`, `eta_D_tilde`, `_eta_D_tilde_top` need `centers` (S2: base point store) | | graph |
| `_PROBE_JP_ROWS` sv:491 | `Jp` routes | same (raw route via `_COR`) | | | |
| `_PROBE_CURVATURE_ROWS` sv:499 | tilde-dot rows, `Kp` | inside | via `_COR`; S2 reads the base point store | | |
| `_PROBE_ROWS`, `_APPLY_ROWS`, `_ENTRIES_ROWS`, `_ROWS`, `_GRAPHS`, `_PROBE_GRAPH`, `_PROBE_COREWISE_GRAPH`, `_KINDS` sv:523-759 | the assembled graphs | same | | | everywhere |
| `_APPLY_Z_ROWS` sv:531 | `z = close(mu)` | inside | S1: needs `centers`. S2: a new route `close(mu_term(mu[d−1], G[d−1], xi[d−1]))` | bond `d` of `mu` is the point's | graph |
| `_APPLY_ADJOINT_ROWS` sv:535 | apply tilde rows | inside | `nu_L_tilde`, `eta_D_tilde`, `_eta_D_tilde_top` need `centers` | | |
| `_APPLY_JP_ROWS` sv:549 | `close(mu_R_dot)`, `close(mu_dot)` | same | | `mu_R_dot[d]` is a frame quantity | |
| `_APPLY_CURVATURE_ROWS` sv:555 | | inside | as probe's | | |
| `_ENTRIES_STEPS`, `_ENTRIES_SIZED`, `_ENTRIES_FULL`, `_ENTRIES_OWN_ROWS` sv:577-745 | the entries derivation | same | | | |
| `_entries` sv:583 | derive entries rows | same | | | import time |
| `_ZERO_NAMES`, `_ZERO_REASON` sv:609-616 | zero names of apply/entries | same | | | |
| `_made`, `_public`, `_deps` sv:619-633 | graph walks | same | | | |
| `_JP_PATHS`, `_twin`, `_jp_twins` sv:640-681 | `JtJp` twins | same | | | |
| `_COREWISE_RENAME`, `_COREWISE_DROP` sv:689-696 | corewise derivation | same (S1) / inside (S2) | S2: corewise binds the base point store, `L = G[:d−1]` | | |
| `_corewise` sv:699 | derive the corewise graph | inside | strip `'centers'` from needs (or put it in `present`) | | import time |
| `_manifold` sv:730 | the manifold graph | same | | | |
| `_STORES` sv:761 | `{D, U, L, R}` | same (S1) / inside (S2: add the base point store) | | | |
| `_ARGUMENTS` sv:762 | readable arguments | same | `Vc` stays as the bound name | | |
| `_INTEGER_ARGUMENTS`, `_DRIVERS` | | same | | | |
| `_DIRECTION_MASKS` sv:772 | **dead** (never read) | same | noted, left alone | | none |
| `_BOND_OFFSET` sv:776 | site to bond offset by letter | same (S1) / inside (S2: per variable) | | | `_at_sites` |
| `_base`, `_letter`, `_table_name` sv:779-796 | name parsing | same | | | |
| `_SHAPES` sv:801 | variable shapes | same (S1) / inside (S2: per-variable bond ranges) | | `mu`, `nu`, `mu_tilde`, `nu_tilde` | many |
| `_KIND_SHAPES` sv:846 | apply/entries shapes | same | | | |
| `_CORE_LEGS` sv:862 | legs per core | inside | add `Hc` (and S2 the base point store) | | tests |
| `_BLOCK_CORES`, `_COREWISE_BLOCK_CORES`, `_USUAL_BASIS`, `_MODE_SIGNS`, `_MANIFOLD_NAME` | legs | same | | | tests |
| `_leg`, `_block_legs` sv:881, 902 | a variable's leg | same | | | tests |
| `_closure` sv:913 | the closure | same | | | `_closure_facts` |
| import-time reachability loop sv:952-955 | every corewise name reachable | inside | present includes `'centers'` on corewise, or needs are stripped | | |
| `_names` sv:958 | wantable names | same | | | |
| `HeldVariables` sv:974 (+ `slots`, `_require_slot`, `keys`, `__getitem__`, `__contains__`, `__iter__`, `__len__`, `__eq__`, `with_values`) | held slots | same (S1) / inside (S2: `len=d` comments on four slots) | | | optimizers, fitting, entries |
| `_Setting` sv:1104 | call setting | same | `sizes` comment: full bond tuples | | |
| `_bonds` sv:1120 | bond sizes of a store | same (S1) / inside (S2: boundary 1, site ranges) | | §4 #1 | `_read_setting` |
| `_core_shapes` sv:1125 | | same | | | |
| `_read_K` sv:1138 | the K stack | same | | | |
| `_read_setting` sv:1181 | sizes, W, C, K | same (S1, given internal stores) / inside (S2) | | §4 #2-4 | engine |
| `_check_stacks` sv:1240 | structural checks | signature | `Vc` → `centers` (the used slices); S2: per-store counts | | engine |
| `_check_data_space` sv:1336 | y, full weight | same | | | |
| `_entry`, `_shape`, `_count`, `_expected`, `_is_block`, `_check_form`, `_PER`, `_per`, `_check_held` sv:1360-1473 | shapes, held checks | same (S1) / inside (S2: bond ranges) | | | |
| `_site_body`, `_sweep_body` sv:1481-1503 | memoized bodies | same | | | |
| `_with_end` sv:1506 | join a sweep's start | same | | | |
| `_at_sites` sv:1515 | bond reads at sites | same (S1) / inside (S2) | | §4 #12 | `_run` |
| `_run` sv:1523 | run one row | same (S1) / inside (S2: site ranges, start size, the end core) | | §4 #13-18 | engine |
| `_leaves`, `_cast` sv:1562-1577 | | same | | | |
| `_TUCKER`, `_UNIFORM_MASKS`, `_SIZE_MASKS`, `_STORE_FAMILY` sv:1592-1609 | mask tables | same (S1) / inside (S2: per-store parts; `_STORE_FAMILY` adds the base point store → `'left'`) | | §4 #19, 22 | |
| `_families` sv:1612 | mask families | inside | build `(d + 1)`-row left and right families with boundary rows | | engine |
| `_masked`, `_mask_variable`, `_uniform_index` sv:1625-1695 | masking | same (S1) | | | |
| `_closure_facts` sv:1702 | facts and closure | signature | `centers` for `Vc`; refuse `centers=` on a corewise call; the four-variable refusal without centers (S1) | | engine, `computed_names` |
| `frame_shape`, `frame_stack_shape`, `frame_padded_width` sv:1751-1827 | read a frame | same | doctests build `(B, G, G, G)` frames (1763, 1789, 1815): their meaning changes, though the shapes there still pass | | `fitting.py:453-480, 706` |
| `computed_names` sv:1830 | pure query | signature | `centers=` for `Vc=` | doctest outputs change (§6) | `fitting.py:687` |
| `frame_form` sv:1901 | layout and call | same | counts unchanged; doctest `(B, G, G, G)` | | many |
| `_require_layout`, `_require_ragged_engine_sample` sv:1959-2016 | | same | | | entries |
| `_DIRECTION_CORES` sv:2020 | words | same | | | |
| `_require_uniform_engine_arguments` sv:2023 | uniform entry checks | signature | `Vc` → `centers` | | engine |
| `sampling_variables` sv:2085 | the engine | signature | `(kind, frame: (D, U, L, R) L, R len=d−1, sample, want, order=(), y, block_weight, full_weight, variations, core_directions, centers: Optional[(Vc, Hc)] = None, sum_over_samples, held)` | the adapter at entry (S1); docs | ~30 in the entries; `fitting.py:689` |

### 12.2 `sampling_steps.py`

| today | what it is | fate | what changes |
|---|---|---|---|
| `__all__` st:63, `_leaf_order` :66 | | same | |
| `xi_step` :77, `mu_step` :91, `nu_step` :105, `eta_step` :121, `z_step` :136 | plain steps, per site | same | |
| `xi_tilde_step` :153, `mu_tilde_step` :166, `nu_tilde_step` :184, `eta_tilde_step` :202, `eta_tilde_top_step` :220, `V_tilde_step` :247, `H_tilde_step` :272 | tilde steps | same | |
| `xi_dot_step` :310, `mu_dot_step` :323, `nu_dot_step` :346, `eta_dot_step` :369, `Jp_step` :392 | dot steps | same | S2: a zero end core is fed by the driver, not the step |
| `xi_tilde_dot_step` :415, `mu_tilde_dot_step` :428, `nu_tilde_dot_step` :461, `eta_tilde_dot_step` :494, `eta_tilde_dot_top_step` :527, `V_tilde_dot_step` :568, `H_tilde_dot_step` :592 | tilde-dot steps | same | |
| `eta_top_step` :661, `eta_dot_top_step` :684, `V_top_step` :716, `H_readout_step` :734 | apply readouts | same | |
| `xi_gather_step` :761, `w_one_hot_step` :777, `V_scatter_step` :803, `_numpy_set` :836 | entries | same | |
| `_modes` :855, `_with_K` :884, `_weighted_sum` :908, `identity_step` :930 | | same | |
| `close_step` :943 | apply output at bond d | same (S1) / inside (S2) | S2: a new step for `z` (sum of `mu_term(mu[d−1], G[d−1], xi[d−1])`), `close_step` keeps `Jp`. The "with tails" comment applies to corewise only. |
| `Jp_norm_sq_step`, `w_tilde_step`, `g_step`, `r_step`, `f_step`, `r_block_sumsq_step` :958-1081 | whole steps | same | |
| `start_ones`, `start_zeros`, `start_node` :1088-1124 | start values | same | the caller's `size` changes in S2 |
| **new (S2)** `close_last_step` (name not picked) | apply's and entries' `z` through the last TT center | new | |

### 12.3 The entry modules

| today | fate | under the design | callers |
|---|---|---|---|
| `probing.__all__`, `t3_probe` :54, `t3_probe_ambient_transpose` :180, `t3_probe_corewise_tangent` :254, `t3_probe_corewise_transpose` :301, `t3_probe_corewise_hessian` :370, `_require_per_mode` :429, `_dense_contract_one_mode` :441, `_dense_jet` :464, `dense_probe` :534 | same | doctests use `frame, variations = t3_orthogonal_representations(x)` with the frame unused (73-77, 333-337, 405-409): rename to `centers` or drop | `tucker_tensor_train.py`, ref, tests |
| `tv_probe` probing:92 | inside | `(frame, variations, ww, order)`, frame `L`, `R` len `d−1` | `manifold.py:749` |
| `tv_probe_transpose` probing:129 | inside | returns a covector's coordinates | `manifold.py:832` (moves to `T3Frame`) |
| `apply.__all__`, `t3_apply` :39, `t3_apply_ambient_transpose` :73, `t3_apply_corewise_*` :225-325, `dense_apply` :385 | same | | |
| `tv_apply` apply:141, `tv_apply_transpose` apply:174 | inside | as `tv_probe` | `manifold.py:879, 969` |
| `entries.__all__`, `t3_entries` :47, `t3_entries_ambient_transpose` :93, `t3_entries_corewise_*` :239-342, `dense_entries` :403 | same | | |
| `tv_entries` entries:151, `tv_entries_transpose` entries:186 | inside | | `manifold.py:924, 996` |
| `ut3_sampling.__all__`, `UT3Data` :51, `ut3_entries/apply/probe` :54-79, `ut3_full_sum` :93, `ut3_*_corewise_*` :115-313 | same | | `uniform_tucker_tensor_train.py` |
| `utv_probe/apply/entries` utv:39-72 | signature | `coordinates: (V_sc, H_sc)` | `uniform_manifold.py:557-640` |
| `_gauge_masks_over_Knew` utv:88, `_remasked_transpose_output` utv:101 | leaves | meaningless once `UT3VariationsMasks` goes; the engine already masks the blocks | utv transposes |
| `utv_probe/apply/entries_transpose` utv:114-154 | signature | return `(V_tilde, H_tilde)` | `uniform_manifold.py:645-740` |

### 12.4 `backend/reference/sampling_definitions.py`

| today | fate | what changes |
|---|---|---|
| `__all__` :158, `_KINDS` :212, `_read_jet_shape` :215 | same | |
| `_Setting` :234 | inside | adds `G` (and site-indexed `L`, `R`) |
| `_setting` :253 | signature | takes `centers`; `L`, `R` of `d − 1`; accepts a corewise `(B, G)` (G9) |
| `_complex`, `_on_grid`, `_taylor`, `_each`, `_per_mode`, `_no_index`, `_need`, `_swap`, `_others` :326-427 | same | |
| `_BOND`, `_TUCKER`, `_MODE` :438-440, `_einsum` :443 | same | |
| `_subnetwork` :460, `_left_side` :492, `_right_side` :506, `_trunk` :521, `_tensor` :542, `_bond_size` :568 | inside | must be given full site-indexed chains; boundary rule (§4 #27-30) |
| `_leaf` :533, `_zeros` :560 | same | |
| `_frame_form` :577 | inside | `R[j:]` |
| `_raw_form` :594 | inside | `G` |
| `_either_form` :611, `_seeded` :627, `_times` :641, `_sum` :648, `_dense_sample` :662 | same | |
| `_z` :674 | inside | `_tensor(S.G, S.D)` |
| `_Jp` :682 | inside (via `_frame_form`) | |
| `_r`, `_map_type_of_z`, `_modes_of_data`, `_check_data_space`, `_check_block_weight`, `_weight_squared`, `_flip`, `_dual_jet`, `_the_seed`, `_at_nodes`, `_pair`, `_basis` :688-861 | same | |
| `_jacobian_transpose` :862 | inside | `R[i:]`; H shape from coordinate shapes (§4 #33) |
| `_objective` :891, `_Kp_by_finite_differences` :901, `_Kp_by_jax` :935, `_Kp` :953 | inside | `G` for `L` |
| `w` :967, `xi` :1127, `xi_U_dot` :1470, `xi_dot` :1772, `xi_tilde` :1899, `xi_tilde_dot` :2328, `V_tilde` :3084, `w_tilde` :1038 | signature (`centers=` kwarg) | bodies same; `w_tilde`, `xi_tilde` need centers via `z` |
| `mu` :1175, `nu` :1262, `mu_tilde` :1963, `nu_tilde` :2033 | signature + inside | end bond via centers (S1), or the shortened range (S2) |
| `eta` :1312, `eta_tilde` :2120, `mu_R_dot` :1521, `nu_L_dot` :1585, `eta_D_dot` :1694 | signature + inside | `R[j:]` / `R[i:]`; boundary sizes |
| `nu_L` :1364, `eta_D` :1413, `mu_dot` :1823, `nu_L_tilde` :2187, `eta_D_tilde` :2253, `mu_tilde_dot` :2390, `nu_L_tilde_dot` :2467, `eta_D_tilde_dot` :2543, `V_tilde_dot` :3200, `H_tilde_dot` :3261, `Kp` :3013 | signature + inside | `G`; need `centers` |
| `z` :2627, `r` :2725, `f` :3338, `r_block_sumsq` :3402, `g` :2835 | signature + inside | need `centers` |
| `Jp` :2772, `JtJp_seed` :2900, `JtJp` :2955, `H_tilde` :3140, `Jp_norm_sq` :3479 | signature + inside | frame-form networks `R[j:]` |

### 12.5 Frontend members of this lane

| today | what it is | fate | under the design | callers |
|---|---|---|---|---|
| `_check_core_directions` t3:73 | refuse non-pairs | inside | accept the corewise vector class (G8) | 12 calls |
| `TuckerTensorTrain.{probe,apply,entries}_corewise_tangent` t3:4134, 4175, 4186 | `J x_dot` | signature | `v: T3CorewiseTangent` | tests |
| `TuckerTensorTrain.{probe,apply,entries}_corewise_transpose` t3:3863, 4042, 4103 | `Jᵀ c` in the cores | signature | `-> T3CorewiseCotangent` | tests |
| `TuckerTensorTrain.{probe,apply,entries}_corewise_hessian` t3:4199, 4248, 4266 | the curvature term | signature | `v: T3CorewiseTangent -> T3CorewiseCotangent` | tests |
| `TuckerTensorTrain.pushforward` | the tensor a corewise vector stands for | new | `(v: T3CorewiseTangent) -> TuckerTensorTrain` | |
| `UniformTuckerTensorTrain.*_corewise_*` ut3:894-1077 (9) | uniform twins | signature | `UT3CorewiseTangent` / `UT3CorewiseCotangent` | tests |
| `UniformTuckerTensorTrain.pushforward` | | new | `-> UniformTuckerTensorTrain` | |
| `T3Tangent.probe/apply/entries` manifold:693, 836, 881 | `J v` | inside | pass `self.coordinates` | users |
| `T3Tangent.probe/apply/entries_transpose` manifold:752, 927, 973 | `Jᵀ c` | moves | `T3Frame.probe_transpose(ww, c, …) -> T3Cotangent` | `fitting.py`, tests |
| `UT3Tangent.probe/apply/entries` uniform_manifold:557, 593, 619 | | inside | | |
| `UT3Tangent.*_transpose` uniform_manifold:645, 696, 717 | | moves | `UT3Frame.*_transpose -> UT3Cotangent` | |

---

## 13. Gaps and conflicts

**G1. The SPEC's engine bullet does not fix the shapes of `mu`, `nu`, `mu_tilde`, `nu_tilde`.** The design session
notes "mu over the `d − 1` left cores gives bonds `0 … d−1`, nu … bonds `d … 1`", and SPEC §5 says the engine "forms
the base point's TT cores once at entry". If the sweeps are shortened, four public variables change type (`d`
entries; `nu` and `nu_tilde` indexed from bond 1), `HeldVariables` and the docs' index rule change, and indexing
becomes per variable (§5 slice 2). If not, the frame-only call needs placeholders in two slots and a refusal for four
variables. Options: (a) slice 1 permanent: full chains, the end bonds of those four are the point's and need
`centers` when wanted; (b) slice 2: shortened variables, per-store site ranges, a zero end core for the frame dot
sweeps, a new apply `z` route. **Recommendation: build (a) as slice 1. Then bring (a) against (b) to the maintainer
as a choice of the variables' types, with this cost list.** Reversing (a) later is slice 2 itself; reversing (b) is
undoing a public type change.

**G2. The frame dot sweeps need all `d` sites.** `mu_R_dot` reads `R` at site 0 and `_frame.nu_L_dot` reads `L` at
site `d−1`, both × 0; `_frame.eta_D_dot` reads both. SPEC §5 does not say how a `d − 1` store serves a `d`-site sweep.
Options: a zero core at the missing site (smallest; mathematically "the term through a core the frame lacks is zero");
a split first step with a start node (changes the drivers and `_frame.eta_D_dot`). Recommendation: the zero core,
assembled at entry, documented as that statement.

**G3. The apply and entries kinds' `z` needs `mu` at bond `d`**, which the frame does not reach. SPEC §5 lists `z` of
these kinds among the rows that need centers, but no route is given. In slice 1 the internal `L` carries `Hc[d−1]`,
so `close_step(mu)` is unchanged. In slice 2 a new route is needed (one extra step reading `Hc[d−1]`; a second full
sweep would double apply's left sweep). The new step needs a name: candidates `close_last_step`, `z_close_step`.

**G4. Ragged `xmap`/`xscan` truncate silently** (`backend/base/common.py:172, 240`: the length is `len(xs[0])`). Any
slice that passes a `d − 1` store into today's drivers gets wrong answers with no error on ragged and an error on
uniform. Options: a length check in `ragged_scan`/`ragged_map` (outside this lane, but a cheap guard), or never pass
stores of mixed length (slice 1). Recommendation: both. The check is a structural raise, in line with "Errors and
checks".

**G5. `z`'s two probe routes both need `centers`**, so route 2 (`eta_D`, `D`) is never taken on a manifold call. It
stays for the corewise graph. SPEC §5's "z without the Tucker centers" no longer describes a manifold case. No action
needed beyond the docs; noting the dead route.

**G6. The start size of a sweep.** "The store's first read's end bond sizes its start" (module docstring 26-28,
`sv:1543`) is wrong in slice 2 for `mu_R_dot` (`R[0]` is the site-1 core) and `_frame.nu_L_dot`, and an IndexError
for `d = 1`. On a manifold call the rule becomes "a boundary bond has size 1". On a corewise point, which keeps its
tails, it stays "the store's end bond". Two rules by call type; the docstring must say which.

**G7. `d = 1`.** The frame's `L` and `R` are empty (ragged `()`, uniform zero-slice supercores, masks of 0 rows). In
slice 1 the adapter gives one-core internal stores, fine. In slice 2: `_bonds`, `store[0]`, `start` stacks, the
uniform padded width of an empty `L_sc`, and a jax scan of length 0 all need care. The SPEC does not mention
`d = 1`. Recommendation: a `d = 1` case in the engine tests whichever slice is built.

**G8. The corewise classes and the `K` stack.** The transposes with `sum_over_samples=False` return `W + K + C`
stacks. A `T3CorewiseCotangent` "has no frame and no base point" (SPEC §3.6), yet stacking along `K` (§3.6) needs to
know where `C` begins. The class must hold `len(C)` or the point's structure (the SPEC says "with the tensor's
structure"; that has to include `C`). Also undecided: whether the tensor's corewise methods still accept a raw pair
`(dB, dG)`. Today `_check_core_directions` *requires* the raw pair. The SPEC's "take a `T3CorewiseTangent`" reads as
exclusive. Accepting both is a second form of one argument, which the library has avoided (O-49). Recommendation: the
class only, with the refusal naming `T3CorewiseTangent(…)`; the backend functions keep raw tuples.

**G9. The dense reference and the corewise point.** Today the reference reads a corewise point as `(B, G, G, G)`. With
the new indexing the corewise frame is `(B, G, G[:d−1], G[1:])`, and the point-dependent definitions then need
`centers` to recover `G`. Options: accept `(B, G)` directly as the engine does; or keep a four-store form plus
centers. Recommendation: accept `(B, G)` directly. It is "the same arguments" as the engine.

**G10. The uniform adapter relies on the centers' boundary being one real slot.** Re-padding `Hc[d−1][..., :1]` to
`rL_pad` drops any other slot. SPEC §4 makes squashing unconditional, so the library's own centers satisfy it. A user
passing centers built otherwise gets a silent wrong answer. Option: a structural check is impossible (the boundary has
no stored mask); document it as the centers' precondition. Recommendation: document it in the engine's `centers`
parameter.

**G11. `t3_corewise_frame` and the boundary rule.** `pushforward` is `tv_to_t3` at the corewise frame
`(B, G, G[:d−1], G[1:])`. A point with tails gives that "frame" boundary bonds above 1, against "a frame's boundary
bonds have rank 1 (D)". `tv_to_t3` closes with ones, so the algebra is right. But it is a four-store tuple that is not
a frame under the rule. Options: state that `t3_corewise_frame` returns a four-store tuple for the tangent formula,
not a frame (SPEC §3.6 nearly says this); or squash first (which changes the cores the vector is in, so it is
wrong). Recommendation: the first, in its docstring.

**G12. `computed_names`' documented example changes behaviour.** With `centers=` the line-search closure is the `Vc`
route, so the printed sets (`sv:1879-1883`) change. Optimizers already pass `Vc`, so their cost is unchanged.
Docs-only.

---

## 14. Size

| Area | Lines | Mechanical / thought |
|---|---|---|
| `sampling_variables.py`, slice 1 | ~150-200 touched: the adapter with the uniform re-pad (~40, thought), `_families` boundary rows (~10, thought), `centers` in signatures, checks and docstrings (~60, mechanical), `needs` on ~25 rows and the module's graph tables (~40, mechanical), the four-variable refusal (~10), corewise `present` (~3) | mostly mechanical; the adapter and the masks need thought |
| `sampling_variables.py`, slice 2 (if chosen) | ~250-350 more: bond ranges, site ranges, drivers, the end core, the new `z` route, masks, corewise binding, docs tables | thought throughout; the off-by-one risk is concentrated here |
| `sampling_steps.py` | 0 (S1); ~20 (S2) | |
| entry modules | ~40: utv returns, two helpers leave, ~15 doctests | mechanical |
| reference | ~60 body lines (thought: `_setting`, `_frame_form`, the chain helpers, `_jacobian_transpose`); ~40 signature lines; ~130 doctest lines (45 frames) | mostly mechanical |
| tensor class corewise methods | ~18 signatures and docstrings (~150), `pushforward` ×2 with doctests (~60) | mechanical except `pushforward` |
| `T3Tangent`/`UT3Tangent` sampling methods | ~30 in bodies; the six transposes move (~150 with docstrings) | mechanical |
| tests | `test_sampling_typed.py` ~40 lines; the corewise methods' users in ~20 test files | mechanical, wide |
| docs | `docs/sampling_variables.md` §"The network", the example, the Types tables (~40) | thought for the wording |
