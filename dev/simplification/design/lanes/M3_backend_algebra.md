# Lane M3: the backend algebra of frames and tangents, mapped onto the design

Files: `t3toolbox/backend/algebra/` `fv_conversions.py`, `fv_operations.py`, `tv_operations.py`, `ufv_conversions.py`,
`ufv_operations.py`, `ufv_masking.py`, `utv_operations.py`, and the frame/variations/centers parts of `sharing.py`,
`ranks.py`, `stacking.py`. All line numbers are today's, on branch `graded-messages`.

Notation. Today's stores are `L_lib[0..d-1]`, `R_lib[0..d-1]` (the carriers are `L_lib[d-1]`, `R_lib[0]`). The design's
stores are `L[e] = L_lib[e]`, `R[e] = R_lib[e+1]`, `e = 0..d-2`. Centers `(Vc, Hc)`, `d` each. Library bonds `0..d`;
internal bond `e` of the SPEC is library bond `e+1`. "Slot masks" are the masks of a coordinate slot (today's
"variation masks").

**Checks run** (scripts kept beside this report, `m3/check_m3.py`, `m3/check_m3_uniform.py`; random T3, `d = 4`,
shape `(5,6,7,8)`, Tucker ranks `(3,4,2,5)`, TT ranks `(2,3,4,3,2)`, so tails at both ends and every size different).
Each numbered claim below marked **[checked k]** refers to the printed line `[k]` of those scripts. Results:

| # | Claim | Result |
|---|---|---|
| 1 | `Hc[d-1]` is today's `L_lib[d-1]` and `Hc[0]` is today's `R_lib[0]` (bitwise); boundary legs of `Hc[0]`, `Hc[d-1]`, `U[0]`, `U[d-1]` are 1 | `True True`; all 1 |
| 2 | `S_i^T = <U_i, Hc_i>`, `T_e = <L_e, Hc_e>`, `T_e = <Hc_{e+1}, R_e>` equal today's zipper factors; `‖X‖ = ‖S_0^T‖ = ‖Hc[d-1]‖ = ‖Vc[0]‖` | agree to 5e-12 abs (values of size ~1e3); norms to 6e-16 rel |
| 3 | `tv_to_dense` / `tv_to_t3` with the design's indexing equal today's; shift = add `Hc[d-1]` to `H[d-1]` gives `X + v`; retraction equal to today's | 0.0, 7e-16, 2e-16, 0.0; target TT ranks `(1,3,4,3,1)` both ways |
| 4 | both gauge projections with `d-1` left cores (oblique with the restated carry) equal today's; result gauged | 4e-16, 8e-16, 2e-15 |
| 5 | lift with factors from `(frame, centers)`: `dΦ(θ)[θ̂] = Φ_F v`, `θ = (D, L ++ (Hc[d-1],))` is today's `(D, L_lib)` | 1.6e-14; `True` |
| 6 | each of the `2d` centers alone in its slot of the design frame gives the point `T(D, L ++ (Hc[d-1],)) = X` | 3e-16 rel |
| 7 | reverse: new `L = rev(old R)`, new `R = rev(old L)`, centers reversed slotwise; tangent and base point reverse; new stores orthonormal | 4e-16, 3e-16, 1e-15 |
| U1–U5 | uniform: boundary rows of today's frame masks have one real slot (slot 0); design slot masks `[bnd ++ left_int]`, `[right_int ++ bnd]` equal today's variation masks; uniform shift by `include_shift` equals adding `Hc_sc[-1]` as a coordinate; lift pass-through real block is `[[1]]` | all as stated |
| — | `numpy`/`jax` `einsum` and `contract` broadcast a size-1 leading `d` label silently; `numpy_scan` truncates to `len(xs[0])` silently, `jax.lax.scan` raises; a ragged zipper over an empty store fails to unpack | see Indexing hazards H-A..H-D |

---

## 1. Every read of a carrier, today and under the design

R11 §1.3 is verified for the ragged files; the uniform rows below extend it (read, not only grepped).
"Today reads" says which carrier the code touches; "Design reads" says what it reads instead.

| Function (file:line) | Today reads | Design reads |
|---|---|---|
| `t3_orthogonal_representations` (fv_conversions.py:123) | creates `L_lib[d-1]` (left-sweep remainder, 220/106 of tt_orthogonalization) and `R_lib[0]` (right-sweep remainder, 237) | creates nothing in the frame; both are already in `Hc` (§2) |
| `t3_corewise_frame` (fv_conversions.py:30) | puts `G[d-1]` in the `L[d-1]` slot and `G[0]` in `R[0]` | nothing; the corewise frame becomes `(B, G, G[:-1], G[1:])` (gap G9) |
| `fv_to_t3` (fv_conversions.py:44) | none (`left[:ii]`, `right[ii+1:]` never reach a carrier) | none; `right[ii+1:]` becomes `right[ii:]` |
| `fv_frame_reverse` (fv_operations.py:163) | passes both through (new `L[d-1]` = old `R[0]` reversed) | nothing; the centers reverse separately (new `Hc[d-1]` = old `Hc[0]` reversed) **[checked 7]** |
| `fv_frame_orthogonality_residual` (fv_operations.py:191) | exempts both (`range(d-1)`, `range(1,d)`, 223/226) | nothing to exempt: every core of every store |
| `fv_frame_consistency_residual` (fv_operations.py:437) | `L_lib[d-1]` in `T(D,L)`, `R_lib[0]` in `T(D,R)` | leaves; its content is the `Hc[0]` term of the centers residual (§7) |
| `fv_centers_consistency_residual` / `_centers_residual_of` (509 / 405) | `L_lib[d-1]` in the reference `T(D,L)` (415) and in `base_at_site` (428); never `R_lib[0]` (`R_absorbed[ii+1:]`) | the last TT center `Hc[d-1]` as the reference's last core |
| `fv_zero_point_frame` (fv_operations.py:627) | creates zero carriers (763, 765); exempts them from admissibility (742-743) | nothing; the zero point is the frame with zero centers |
| `fv_center_factors` (fv_operations.py:775) | `L_lib[d-1]` through the zipper (`ZZ[d-1] = <L_lib[d-1], R_lib[d-1]>`) and `H_{d-1} = L_lib[d-1]`; `R_lib[0]` enters `ZZ[0]`, which is unused | every `Hc[i]` (local formulas) or only `Hc[d-1]` (zipper kept): §3, gap G6 |
| `fv_lift_factors` (fv_operations.py:884) | through `fv_center_factors` (`L_lib[d-1]`); `‖X‖` from `S_0^T` | the centers, through the factors |
| `tv_to_dense` (tv_operations.py:51) | `include_shift`: `T(D, L_lib)` (83) | nothing; `include_shift` goes |
| `tv_to_t3` (tv_operations.py:201) | `include_shift`: `L_lib[-1]` (321), and `L_lib[0]` at `d = 1` (278, which is the carrier there) | nothing; the caller adds `Hc[d-1]` to `H[d-1]` |
| `tv_orthogonal_gauge_projection` (89) | exempts `L_lib[d-1]` (`left[:-1]`, 126) | nothing |
| `tv_oblique_gauge_projection` (143) | none (`L[ii]`, `ii ≤ d-2`; `R[ii+1]`, `≥ 1`) | none |
| `tv_project_dense_onto_tangent_space` (364) | none (`left[ii]`, `ii ≤ d-2`; `right[jj]`, `jj ≥ 1`) | none |
| `tv_project_t3_onto_tangent_space` (332) | none (via `t3_linalg._inner_product_frame_transpose`, `left[:-1]`, `right[1:]`, t3_linalg.py:745-746) | none |
| `tv_corewise_lift`, `_transpose` (475, 566) | `L_lib[d-1]` through the factors; output is a variation of `(D, L_lib)` | `Hc[d-1]` through the factors and as the last core of `θ` |
| `tv_gauge_residual` (749) | exempts `L_lib[d-1]` (`left[:-1]`, 825) | nothing |
| `tv_retract` (848) | `L_lib[-1]` (shift, via `tv_to_t3`); target rank `rL_d` (881) | `Hc[d-1]` from `centers`; target boundary ranks 1 |
| `ut3_orthogonal_representations` (ufv_conversions.py:60) | creates both (via fv_conversions); masks `d+1` (111-115) | creates neither; masks `d-1` |
| `ut3_corewise_frame` (ufv_conversions.py:122) | as ragged | as ragged (G9) |
| `ut3frame_to_t3frame`, `t3frame_to_ut3frame` (141, 197) | pass both through; `left_ranks` `d+1` incl. `rL_d` (233-234) | nothing to pass; `d-1` ranks |
| `ufv_frame_reverse` (ufv_operations.py:228) | passes both through | nothing |
| `ufv_frame_orthogonality_residual` (278) | exempts (`mleft[:-1]`, `mright[1:]`, `lm[1:-1]`, `rm[1:-1]`, 302-303) | nothing |
| `ufv_frame_consistency_residual`, `ufv_centers_consistency_residual` (338, 379) | as ragged, via `_masked_frame_as_ragged` | as ragged |
| `ufv_zero_point_frame` (439) | via ragged (zero carriers) | nothing |
| `ufv_lift_factors` (517) | zipper over all `d` slices reads `L_sc[d-1]` (595-597); `ZZ[d]` boundary ones; the last `bond_pinvs` slot is a pass-through (610-611) | `Hc_sc` |
| `ufv_tied_lift_factors` (647) | via `ufv_lift_factors` | via it |
| `utv_to_ut3` (utv_operations.py:188) | `include_shift`: column 0 of `L_sc[-1]` (298-300) | nothing (path goes) |
| `utv_retract` (333) | via `utv_to_ut3(include_shift=True)`; ranks from `frame_left_mask` `d+1` incl. bond `d` (363) | `Hc_sc[-1]`; boundary ranks 1 |
| `utv_corewise_retract` (380) | reads `frame_data[2]` whole as `G` (398), i.e. the carrier slot holds `G[d-1]` | takes the point itself (G9) |
| `utv_orthogonal_gauge_projection` (449) | **reads** `L_sc[d-1]` (gram over all `d` slices, 473) and discards slot `d-1` (475) | nothing |
| `utv_oblique_gauge_projection` (500) | **reads** `R_sc[0]` at step 0 (times a zero carry) and `L_sc[d-1]` at step `d-1` (projection discarded, 532) | nothing |
| `utv_gauge_residual` (537) | **reads** `L_sc[d-1]` (565) and discards it (`dev_tt[:-1]`, 576) | nothing |
| `utv_project_ut3_onto_tangent_space` (580) | exempts (`left_sc[:-1]`, `right_sc[1:]`, 608-609) | nothing |
| `utv_corewise_lift` (673) | via the factors; output masks `(down, left)` with `left` `d+1` incl. bond `d` (729-730) | the point's TT masks `[bnd ++ left_int ++ bnd]` |
| `utv_corewise_lift_transpose` (734) | via the factors | via them |
| `sharing.fv_shared_frame_data` (sharing.py:485) | via `fv_center_factors` (553) | `Hc` passed in |
| `sharing.fv_tied_lift_factors` (728) | via `fv_lift_factors` (805) | via it |
| `sharing.ufv_shared_frame_data` (997) | via the masked zipper (1025) | `Hc_sc` passed in |
| `ranks.compute_orthogonal_representation_ranks` (609) | `left[d] = right[0] = 1` (664, 669) | not returned |
| `ranks.frame_has_minimal_ranks` (725) | compares all `d+1` left and right ranks (744) | compares `d-1`; pads with 1s for `compute_minimal_ranks` |

Three uniform rows are new relative to R11: the uniform orthogonal projection, gauge residual and oblique projection
**read** a carrier slice and discard the result (R11 classed them as exempt). Under the design those slices do not
exist, so the vectorized einsums must be sliced to `d-1` explicitly (hazards H32, H33, H34).

---

## 2. `t3_orthogonal_representations` under the design

Today's sweep (fv_conversions.py:184-264) and where each output piece comes from:

| Step | Today | Produces | Under the design goes to |
|---|---|---|---|
| 0 | `if squash_tails: x = (x[0], tt_squash_tails(x[1]))` (184-186) | boundary bonds 1 | always run; `squash_tails=` removed |
| 1 | down-orthogonalize Tucker cores (217) | `D`, TT cores with `R_i` absorbed | frame `D` |
| 2 | left sweep `tt_left_orthogonalize` (220) | `L_lib[0..d-2]` orthonormal, `L_lib[d-1]` = remainder | `L = L_lib[:-1]`; remainder = `Hc[d-1]` |
| 3 | right sweep over the left chain, `return_variation_cores=True` (237) | `R_lib[1..d-1]` orthonormal, `R_lib[0]` = remainder, `Hc[0..d-1]` (`Hc[d-1]` is the same array as `L_lib[d-1]`, `Hc[0]` as `R_lib[0]`) | `R = R_lib[1:]`; centers `Hc` |
| 4 | up step on `(D, Hc)` (250) | `Vc`, `U` | frame `U`; centers `Vc` |

Returns `((D, U, L_lib[:-1], R_lib[1:]), (Vc, Hc))`. **[checked 1]**: `Hc[d-1]` is `L_lib[d-1]` and `Hc[0]` is
`R_lib[0]`, bitwise, ragged and uniform. **Nothing of today's output lacks a place**: the two dropped cores are
duplicates of two centers. The second output is renamed from "variations" to centers (docstring line 7 and the local
name `variation`, 263).

Signature under the design:

    def t3_orthogonal_representations(
            x:                        T3 data (ragged or uniform),
            already_left_orthogonal:  bool = False,
            uniform_masks:            typ.Optional[...] = None,
    ) -> typ.Tuple[frame, centers]     # frame: L, R with d-1 cores; centers: (Vc, Hc), d each

- `squash_tails=`: removed (SPEC §4). The `if squash_tails` branches at 184 and 200-202 become unconditional.
- `uniform_masks=`: stays; it is the pad-safe uniform sweep, a numerical-stability feature, not frame layout. Its rank
  recurrences (204-212) still run over bonds `0..d` (the sweeps cover the whole chain, remainders included); only
  the returned supercores are sliced (`left_sc[:-1]`, `right_sc[1:]`). The recurrence is the second copy of
  `ranks.compute_orthogonal_representation_ranks` (README "wrong answers", row 2). With squashing forced the copies
  agree; it could call the ranks function and pad its `d-1` output with 1s, or keep its own `d+1` arrays. Either is
  mechanical.
- `already_left_orthogonal=`: stays. With squashing now unconditional it has a precondition: the input's boundary
  ranks must be 1 (summing a tail of a left-orthogonal first core destroys its orthonormality). Today's default has
  the same hazard; the only library caller, `t3svd_orthogonal_representations`, passes squashed T3-SVD output
  (t3_svd.py:100). Gap G7.

---

## 3. Center factors, lift factors, the lift

What they compute from `(frame, centers)`, with every quantity available:

    S_i^T = <U_i, Hc_i>          contract('Caxb,Caub->Cxu', U[i], Hc[i])      i = 0..d-1, (nU_i, nD_i)
    T_e   = <L_e, Hc_e>          contract('Caib,Caic->Cbc', L[e], Hc[e])      e = 0..d-2, (rL[e], rR[e])
          = <Hc_{e+1}, R_e>      contract('Cbic,Caic->Cba', Hc[e+1], R[e])    (equal on consistent centers)
    ‖X‖   = ‖S_0^T‖_F = ‖Hc[d-1]‖_F
    eps   = curvature_damping · ‖X‖

    lift:      Bdot_i = (S_i^T)^{+eps} V_i,   Gdot_e = H_e ×_3 T_e^{+eps} (e ≤ d-2),   Gdot_{d-1} = H_{d-1}
    transpose: V_i = ((S_i^T)^{+eps})^T Bdot_i, H_e = Gdot_e ×_3 (T_e^{+eps})^T,        H_{d-1} = Gdot_{d-1}
    θ = (D, (L[0], ..., L[d-2], Hc[d-1])),   dΦ(θ)[θ̂] = Φ_F v  at eps = 0 on a full-rank frame

**[checked 2, 5]**. The zipper of today (`ZZ = tt_zipper_right_to_left(L_lib, R_lib)`, fv_operations.py:841) is no
longer needed: each factor is one local contraction with the center at its own site. The center factors then stop
returning centers (they are the input).

| Function | Under the design | What changes |
|---|---|---|
| `fv_center_factors(frame)` → `(centers, S^T, T)` | `fv_center_factors(frame, centers) -> (tucker_factors_T, bond_factors)` | no zipper; two local contractions; the centers output goes |
| `fv_lift_factors(frame, damping, rcond)` | `fv_lift_factors(frame, centers, damping, rcond) -> LiftFactors` | passes `centers` on; `LiftFactors` unchanged |
| `tv_corewise_lift`, `_transpose` | `(frame, variations, lift_factors)` unchanged | body unchanged; docstring: `θ = (D, L ++ (Hc[d-1],))`; the `Gdot` shape comment (489, 575) reads "shaped like the base point's TT cores" |
| `ufv_lift_factors(frame_data, damping, rcond)` | `(frame_data, centers_sc, damping, rcond)` | `T_sc = contract('dCaib,dCaic->dCbc', L_sc, Hc_sc[:-1])`; `S^T_sc = contract(U_sc, Hc_sc)`; bond masks `rows, cols = lm, rm` (today `left_mask[1:-1]`, `right_mask[1:-1]`, 617); the `d == 1` branch stays |

One choice is open (gap G6): the lift really depends on the point only through `Hc[d-1]` (the zipper of
`L[1:] ++ (Hc[d-1],)` against `R` gives every `T_e`), while the local formula uses every `Hc_e` and so is exact only
on consistent centers.

---

## 4. `tv_to_t3` without `include_shift`, and the retraction

The doubled-rank block structure does **not** change. Today the first and last block cores already use only `L_lib[0]`
and `R_lib[d-1]`, which are genuine frame cores; the carriers enter only through the shift. With `d-1` stores:

| Block core | Today | Design |
|---|---|---|
| site 0 | `[[H_0, L_lib[0]], [U_0, 0]]` | `[[H_0, L[0]], [U_0, 0]]`, same expression |
| site `i`, `1 ≤ i ≤ d-2` | `[[R_lib[i], 0], [H_i, L_lib[i]]]` over `[D | U]` | `[[R[i-1], 0], [H_i, L[i]]]`: **the right index shifts** |
| site `d-1` | `[[R_lib[d-1]], [H_{d-1} (+ L_lib[d-1] if shift)]]` | `[[R[d-2]], [H_{d-1}]]` (`right[-1]` is the same expression) |
| `d = 1` | `G = [H_0 (+ L_lib[0]); U_0]` | `G = [H_0; U_0]` |

Doubled TT bonds `1, rR[e]+rL[e] (e = 0..d-2), 1`: unchanged. **[checked 3]**.

    def tv_retract(
            frame:        (D, U, L, R),             # L, R: len=d-1
            centers:      (Vc, Hc),                 # len=d each, stack C
            variations:   (V, H),                   # len=d each, stack K+C
            shared_data:  SharedFrameData | None = None,
    ) -> (tucker_cores, tt_cores)
        shifted = (V, H[:-1] + (H[-1] + Hc[-1],))   # x = Φ_F(0,..,0; 0,..,0,Hc[d-1]); C innermost, so Hc[-1] broadcasts over K
        doubled = tv_to_t3(frame, shifted, shared_data=shared_data)
        tt_ranks = (1,) + tuple(Lc.shape[-1] for Lc in L) + (1,)   # today (L.shape[-3] for all d) + (L[-1].shape[-1],)

Under sharing the shift touches only the last TT slot, so the tied embedding (Tucker slots, `shared_data.centers` in
the `U` slots) is unaffected. Uniform `utv_retract`: same, with `ttv[-1:] + Hc_sc[-1:]` **sliced before adding**
(adding whole supercores aligns `d` with `K`, hazard H14), ranks `concat([1], lm.sum(-1), [1])` per stack element,
and the pad width read from `U_sc.shape[-3]` rather than `frame_data[2].shape[-1]` (377).

---

## 5. Functions that need only the frame

Confirmed from the code: none of these reads a carrier for its value (§1). Index changes:

| Function | Change |
|---|---|
| `tv_gauge_residual` (749) | `zip(left[:-1], H[:-1])` → `zip(left, H[:-1])` (825); drop `scale=` and `_check_gauge_scale_shape` (SPEC §4) |
| `tv_orthogonal_gauge_projection` (89) | `zip(H[:-1], left[:-1])` → `zip(H[:-1], left)` (126) |
| `tv_oblique_gauge_projection` (143) | loop `ii in range(d-1)`: `R = right[ii+1]` → `right[ii]` (192) **[checked 4]** |
| `tv_project_dense_onto_tangent_space` (364) | `right_tt_cores[jj]` → `[jj-1]` (433, 434); the `(1,)` boundary reshapes (411, 427) become correct by rule rather than by assumption |
| `tv_project_t3_onto_tangent_space` (332) | none here; `t3_linalg._inner_product_frame_transpose` drops `[:-1]`/`[1:]` (745-746), and its `d = 1` branch (741-742) reads `left[0]`/`right[0]` shapes that no longer exist; it must read the legs off `U[0]` |
| transport | no backend function: frontend `transport = project_ambient(new_frame, v.to_t3())` (manifold.py:1352). Needs only the two frames. |
| uniform twins | §9 |

---

## 6. Reverse, stacks, shapes, the zero point

- **`fv_frame_reverse`**: body unchanged, still exact: new `L` = `tt_reverse(old R)`, new `R` = `tt_reverse(old L)`,
  `d-1` each. **[checked 7]**. A base point also needs its centers reversed: `(Vc[::-1], tt_reverse(Hc))`, which is
  the coordinates' reverse (the new last TT center is the old `Hc[0]`, now left-canonical). `ufv_frame_reverse`: the
  masks swap and reverse as now (`(dm[::-1], um[::-1], rm[::-1], lm[::-1])`): with `d-1` internal masks this is
  still right, because internal bond `e` reversed is internal bond `d-2-e` on both sides.
- **Stacks**: `tv_unstack_frame_stack`, `tv_stack_frame_stack` and `stacking.*` are generic. Checked: a frame with
  `d-1` stores and with empty stores (`d = 1`) unstacks and restacks. `ufv_unstack_axes`/`ufv_stack_axes` also. The
  uniform coordinate stacks lose their mask handling (gap G3).
- **`fv_variation_shapes`** (96): today `(left[i].shape[-3], down[i].shape[-2], right[i].shape[-1])`. Under the
  design the clean read is **off the up core**, which occupies the same slot: `(up[i].shape[-3], down[i].shape[-2],
  up[i].shape[-1])`. No index shift and no boundary special case. Same for `ufv_variation_shapes` (95):
  `rL, rR = up_sc.shape[-3], up_sc.shape[-1]`.
- **`fv_zero_point_frame`** (627): returns the frame only, with identity-prefix `L[e]`, `R[e]` for every `e`
  (no zero carriers, 763/765); the admissibility check covers every left and right core (742-743 lose `i == d-1 or`,
  `i == 0 or`, and index `right[e]` as the core at site `e+1`). The zero point is `(this frame, zero centers)`, with
  zero centers `fv_variations_zeros(fv_variation_shapes(frame))`. Doctest line 702 (`t3_to_dense((down, left))` is
  the zero tensor) has no meaning; replace it with "the zero centers give the zero tensor". `ufv_zero_point_frame`:
  through the ragged one; unchanged apart from the converters.

---

## 7. The consistency residuals

Today `fv_frame_consistency_residual` compares `T(D, L_lib)` with `T(D, R_lib)`. `T(D, R_lib)` is the term of
`Hc[0]` alone in TT slot 0, and `T(D, L_lib)` is the term of `Hc[d-1]` alone in slot `d-1`. So the frame residual
is one entry of the centers residual, and with the point out of the frame it has no meaning of its own: **leaves**
(SPEC §9 reason 1; its frontend `T3Frame.consistency_residual` leaves too).

What the base point's residual computes:

    P = T(D, (L[0], ..., L[d-2], Hc[d-1]))                       # the point (to_t3 of the base point)
    T_V[i] = T(D with Vc[i] at site i,  L[:i] ++ (U[i],) ++ R[i:])
    T_H[i] = T(D,                        L[:i] ++ (Hc[i],) ++ R[i:])
    residual = max over i of ‖T_V[i] − P‖ and over i < d-1 of ‖T_H[i] − P‖,  divided by max(1, ‖P‖)

That is `2d − 1` differences; `T_H[d-1] = P` by construction. **[checked 6]**: each of the `2d` terms equals `X` to
3e-16. Code changes in `_centers_residual_of` (405): `R_absorbed[ii+1:]` → the right store starting at `ii`
(427, 432); the reference `base_point` and `base_at_site` use `L ++ (Hc[d-1],)` (415, 428). The accurate
difference-norm machinery (`_tt_difference_norm` etc.) is unchanged. Signature `fv_centers_consistency_residual(frame,
centers)`. Its "either family may be `None`" option (517-518) needs a decision (gap G5). `ufv_*` twins: through
`_masked_frame_as_ragged`, which must produce `d-1` left and right cores (335).

---

## 8. Sharing

| Function | Needs under the design |
|---|---|
| `SharedFrameData` (sharing.py:453) | unchanged; its `centers` field holds `Hc[i]` for each group mode, now copied from the input instead of computed |
| `fv_shared_frame_data(frame, groups)` (485) | `(frame, centers, groups)`: `S_i^T = <U_i, Hc_i>` locally (553), `centers = Hc[group]`. The 2026-08-22 note (498-505) about sign consistency still holds: the sweep's own `Hc` pairs with its own `U` exactly, as the zipper did |
| `ufv_shared_frame_data(frame_data, groups)` (997) | `(frame_data, centers_sc, groups)`: mask the frame with its masks and `Hc_sc` with the slot masks, then the ragged path |
| `fv_tied_lift_factors(frame, damping, shared, rcond)` (728) | adds `centers` (passed to `fv_lift_factors`) |
| `fv_share_tucker_variations`, `_tied_filter`, `_tied_filtered_solve[_transpose]`, `fv_tied_ambient_directions`, `fv_tied_variations_residual` | read no frame: same. Doctest of `fv_share_tucker_variations` (619-621) builds TT shapes from `frame_d[2]` (left cores): breaks, must use the slot shapes |
| `ufv_share_tucker_variations`, `ufv_tied_variations_residual`, `ufv_share_tucker_variations_corewise` | take `variations_data` with masks: affected only by gap G3 |
| the tied embedding in `tv_to_t3` / `utv_to_ut3` (237-246; 225-257) | unchanged: `shared_data.centers` replaces `U_i` |

---

## 9. The uniform twins and the masks

Frame masks: `(dm, um, lm, rm)` with `lm`, `rm` of shape `(d-1,)+C+(r,)`; `lm[e]` is internal bond `e` (library bond
`e+1`), i.e. today's `lm[1:-1]` / `rm[1:-1]`. The boundary is `bnd = prefix_mask(ones((1,)+C), r)`, one real slot, the
first; it can be built from `lm.shape` even at `d = 1`. Slot masks (today's variation masks) **[checked U2]**:

    slot_left  = concat([bnd, lm])    # (d,)+C+(rL,): left leg of slot i is bnd (i = 0) or lm[i-1]
    slot_right = concat([rm, bnd])    # (d,)+C+(rR,): right leg of slot i is rm[i] or bnd (i = d-1)

Every frame supercore's leg mask follows from these:

| Supercore | left leg | Tucker leg | right leg | today |
|---|---|---|---|---|
| `U_sc[i]`, `d` | `slot_left` | `um` | `slot_right` | `lm[:-1]`, `rm[1:]` (130, 133) |
| `L_sc[e]`, `d-1` | `slot_left[:-1]` | `dm[:-1]` | `lm` | `lm[:-1]`, `dm`, `lm[1:]` |
| `R_sc[e]`, `d-1` | `rm` | `dm[1:]` | `slot_right[1:]` | `rm[:-1]`, `dm`, `rm[1:]` |

| Function | Under the design |
|---|---|
| `ufv_variation_masks(frame_masks)` (ufv_masking.py:27) | the one function returning slot masks (SPEC §6): body `concat([bnd, lm])`, `concat([rm, bnd])`. Name unchanged until the rename slice |
| `ufv_apply_frame_masks` (89) | the table above; `L_sc` and `R_sc` need their own Tucker-leg masks (`dm[:-1]`, `dm[1:]`), today one `DM_t` serves both (129, 137-138) |
| `ufv_make_frame_masks` (64) | `left_ranks`, `right_ranks` of length `d-1` |
| `ufv_apply_variations_masks` (146) | masks from the frame's slot masks (gap G3) |
| `ufv_variation_masks_over_stack`, `_masks_over_stack` (195, 209) | same (they broadcast whatever they are given) |
| `ufv_frame_widths` (40) | same |
| `ut3_orthogonal_representations` (ufv_conversions.py:60) | returns `(frame_data, centers)`; frame masks from `d-1` ranks; centers are bare `(Vc_sc, Hc_sc)` (their masks are the frame's slot masks); `squash_tails=` removed |
| `ut3frame_to_t3frame` (141) | three loops: `U` over `d` with slot masks; `L` over `d-1` with (`slot_left[e]`, `dm[e]`, `lm[e]`); `R` over `d-1` with (`rm[e]`, `dm[e+1]`, `slot_right[e+1]`) (today one loop, 170-182) |
| `t3frame_to_ut3frame` (197) | `left_ranks = (G.shape[-1] for G in left)`, `right_ranks = (G.shape[-3] for G in right)` (`d-1`); default pad width `max((1,) + ranks)`; `_pad_stack` of an empty list at `d = 1` must give a `(0,)+C+(...)` supercore (today `xnp.stack([])` raises) |
| `ufv_frame_orthogonality_residual` (278) | `mleft`, `lm`, `mright`, `rm` whole (302-303); keep the `if d > 1` guard (a max over an empty axis raises) |
| `ufv_lift_factors` (517) | §3 |
| `utv_to_ut3` (188) | `L[1:-1]` → `L_sc[1:]`, `R[1:-1]` → `R_sc[:-1]` (286-291); `L[:1]`, `R[-1:]` same; `include_shift` branch (297-300) goes; doubled masks unchanged (slot masks are what they are today) |
| `utv_retract` (333) | §4 |
| `utv_orthogonal_gauge_projection` (449) | `gram = einsum(L_sc, ttv[:-1])`; `new_ttv = concat([ttv[:-1] − parallel, ttv[-1:]])` (473-475) |
| `utv_oblique_gauge_projection` (500) | the TT scan must be restated (G10, H33): `xs = (L_sc, R_sc, ttv[:-1])`, carry = the correction `X_e R_e` for slot `e+1`, last slot `ttv[-1] + carry`. **[checked 4]** for the ragged restatement |
| `utv_gauge_residual` (537) | `g_tt = einsum(L_sc, ttv[:-1])`; `devs = concat([dev_tk, dev_tt])` (565, 576); `scale=` goes |
| `utv_project_ut3_onto_tangent_space` (580) | `left_sc[:-1]` → `left_sc`, `right_sc[1:]` → `right_sc` (608-609) |
| `utv_corewise_lift` (673) | output masks `(dm, concat([bnd], lm, [bnd]))`, the point's TT masks (729-730) |
| `utv_corewise_lift_transpose` (734) | output masks = slot masks over `K + C` (756) |
| `utv_corewise_retract` (380) | takes the uniform point `(B_sc, G_sc, shape, masks)`, not a frame (G9) |
| `utv_corewise_inner` (420) | two mask sources: slot masks (manifold coordinates), the point's masks (corewise vectors) (G4) |

**The two recorded wrong answers** (`dev/simplification/README.md`:145, 147):

1. `utv_to_ut3(include_shift=True)` adds only column 0 of the last left core. Under the design the code path goes:
   the retraction adds `Hc_sc[-1]` to `ttv[-1]` as coordinates, two arrays with the same slot masks, which is right
   whatever the boundary. It was also already right whenever the boundary has one real slot: **[checked U3]**, the
   shift by `include_shift` equals the coordinate add to 0.0 on a squashed frame. **No further change is needed.**
2. The lift's pass-through for the last slot is a single 1 at `(0, 0)` (ufv_operations.py:610-611). Under the
   boundary rule the last slot's right leg has exactly one real slot, the first, so the `(0, 0)` entry is the
   identity on the real block **[checked U4]**. **It becomes correct with no change.** The pass-through still rests on
   the rule; a structural check that the boundary mask has one real slot is free (host masks) and would make the
   dependence visible. That is the maintainer's call: CLAUDE.md marks new guards for padding as his decision.

Also resolved: README row 2 (`ut3_orthogonal_representations(squash_tails=False)` returns a frame whose masks say
boundary 1 while the data have tails; reproduced as **[U5]**). The option goes.

---

## 10. Rank arithmetic

`compute_orthogonal_representation_ranks(shape, tucker_ranks, tt_ranks)` (ranks.py:609) takes the point's ranks
(`tt_ranks` of length `d+1`, tails allowed, since the sweep squashes) and returns `(down d, up d, left d+1, right
d+1)` with `left[0] = left[d] = right[0] = right[d] = 1`. Under the design it returns **`left`, `right` of length
`d-1`** (`left[1:-1]`, `right[1:-1]` of today), matching `T3Frame.left_ranks` (SPEC §3.1). Internally the recurrence
still uses the boundary 1s (`up_i = min(down_i, left_i · right_{i+1})` reads `left[0]` and `right[d]`).

Who uses the boundary entries today: never as information (they are always 1), always as structure:

| Consumer | Use | Under the design |
|---|---|---|
| `ufv_conversions.ut3_orthogonal_representations` (111-115) | `d+1` masks | `d-1` masks |
| `padded_frames._frame_stores`, `_rank_stores`, `fv_empty_frame` (117, 141, 257) → `_frame_core_shapes` | shapes of `U[0]`, `U[d-1]`, `L[d-1]`, `R[0]` | `_frame_core_shapes` writes the boundary 1s itself (other lane) |
| `uniform_padded_frames` (166, 194, 203, 655-660, 668, 1001, 1017) | masks; explicit checks `counts[2][0]`, `[-1]`, `counts[3][0]`, `[-1]` == 1 (656) | the boundary checks go (nothing stored) |
| `geometry.require_frame_structure` (optimization/geometry.py:477) | shapes via `_frame_core_shapes` | as padded frames |
| `frame_has_minimal_ranks` (ranks.py:725), called from frame_variations_format.py:432 | `left == right` over `d+1`; `compute_minimal_ranks(shape, down, left)` needs `d+1` | compare `d-1`; pass `(1,) + left + (1,)` |

---

## 11. The mapping table

Callers are library call sites outside the defining line (doctests excluded); a count where there are many.
"same" means untouched by the design.

### fv_conversions.py

| today | what it is | fate | under the design | what changes | callers |
|---|---|---|---|---|---|
| `t3_corewise_frame` :30 | `dπ` written as a four-store frame | inside | `t3_corewise_frame(x_cores) -> (B, G, G[:-1], G[1:])` | slices the left and right stores; needs boundary 1 (G9) | 7: manifold.py:1393, fitting.py:980, t3_linalg.py:793, apply.py:238, probing.py:267, entries.py:254, tv_operations.py:499 (doc) |
| `fv_to_t3` :44 | the T3 of one slot term `Φ_F(e_slot ⊗ c)` | inside | same signature | `right[ii+1:]` → `right[ii:]` (98, 114) | tv_operations.py:75-76, frame_variations_format.py:1345 |
| `t3_orthogonal_representations` :123 | the base point at its orthogonal frame | signature | `(x, already_left_orthogonal=False, uniform_masks=None) -> (frame, centers)` | §2: always squash; return `L[:-1]`, `R[1:]` | 9 sites in 15 files (geometry.py:323, ufv_conversions.py:107, frontend) |

### fv_operations.py

| today | what it is | fate | under the design | what changes | callers |
|---|---|---|---|---|---|
| `VariationShapes`, `Variations` :61, :66 | type aliases | same (rename slice) | | | module |
| `fv_variations_from_vector` :72 | coordinates from a flat vector | same | | | frame_variations_format.py |
| `fv_variation_shapes` :96 | slot shapes of a frame | inside | same | TT legs read off `U[i]` (111) | geometry.py:134, padded_frames.py:278 |
| `fv_variations_zeros` :116, `_randn` :129, `_unit` :141 | coordinate constructors | same | | | frontend, geometry.py |
| `fv_frame_reverse` :163 | mode reversal of a frame | same (body) | same | docstring; `d-1` cores | frame_variations_format.py:691 |
| `fv_frame_orthogonality_residual` :191 | orthonormality defect | inside | same | `range(d-1)` for both `L[e]` and `R[e]` (223-228); no exemptions | frame_variations_format.py:298 |
| `_tucker_down_factors` :237, `_tt_absorb_down_factors` :254, `_tt_left_orthogonal_form` :263, `_largest_magnitude` :275, `_tt_left_orthogonal_norm` :286, `_tt_core_direct_sum` :302, `_tt_difference_norm` :318, `_zero_stack_elements_that_are_not_finite` :336, `_relative_residual` :357, `_per_stack_element_if_the_svd_fails` :368 | the accurate T3-difference-norm machinery of the residuals | same | | | the two residuals |
| `_frame_residual_of` :392 | `‖T(D,L) − T(D,R)‖` | leaves | merges into `_centers_residual_of` (the `Hc[0]` term) | | fv_frame_consistency_residual |
| `_centers_residual_of` :405 | the centers' residual on finite cores | inside | same | reference `L ++ (Hc[d-1],)`; right store from `ii` (415, 427, 428, 432) | fv_centers_consistency_residual |
| `fv_frame_consistency_residual` :437 | agreement of the two stored copies of the point | leaves | SPEC §9 reason 1 (meaningless: the frame holds no point); `fv_centers_consistency_residual(frame, centers)` covers it | | frame_variations_format.py:765, ufv_operations.py:376 |
| `fv_centers_consistency_residual` :509 | how far the `2d` centers are from coordinate vectors of one point | inside | `(frame, centers) -> NDArray # shape=C` | §7; the `None` families (G5) | ufv_operations.py:436; tests |
| `ZERO_FRAME_SEED` :598, `_identity_prefix` :601, `_haar_rows` :613 | zero-point convention | same | | | |
| `fv_zero_point_frame` :627 | the canonical frame at the zero tensor | inside | same signature, `d-1` stores | no zero carriers; admissibility over all cores (742-743, 763-765) | ufv_operations.py:484, geometry.py:408 |
| `fv_center_factors` :775 | `S_i^T`, `T_e` (and today the centers) | signature | `(frame, centers) -> (tucker_factors_T, bond_factors)` | §3; no zipper (841-846) | sharing.py:553, fv_operations.py:956 |
| `LiftFactors` :851 | the lift's damped pseudo-inverses | same | | docstring (uniform pass-through) | |
| `fv_lift_factors` :884 | the lift factors | signature | `(frame, centers, curvature_damping, rcond=None) -> LiftFactors` | passes centers (956) | geometry.py:231, sharing.py:805 |
| `fv_absorb_weights` :970, `fv_weights_consistent` :998, `fv_concatenate_weights` :1036, `fv_kronecker_weights` :1043, `t3weights_to_t3frameweights` :1055, `fv_weighted_norm` :1078, `fv_weighted_inner` :1090 | the experimental tangent metric | moves (SPEC §9, experimental folder) | unchanged bodies: weights are per coordinate slot (`d` each), not per frame core | | frontend, manifold.py |
| — | the point's gauged coordinates | new | `fv_point_coordinates(centers) -> (V, H)`: zeros except `Hc[d-1]` in the last TT slot (SPEC §4; today `geometry.fv_base_point_tangent`) | home here is the orchestrator's (O) | geometry lane |

### tv_operations.py

| today | what it is | fate | under the design | what changes | callers |
|---|---|---|---|---|---|
| `tv_to_dense` :51 | `Φ_F v` as a dense tensor | signature | `(frame, variations)` | `include_shift` goes (82-84) | manifold.py:291 |
| `tv_orthogonal_gauge_projection` :89 | Riesz map on a covector's coordinates | inside | same | `left[:-1]` → `left` (126) | 6 (geometry, manifold, shared_geometry, sharing) |
| `tv_oblique_gauge_projection` :143 | the gauged coordinates of the same vector | inside | same | `right[ii+1]` → `right[ii]` (192) | manifold.py:1235 |
| `tv_to_t3` :201 | doubled-rank T3 of `Φ_F v` | signature | `(frame, variations, shared_data=None)` | §4: no `include_shift`; middle `right[ii]` → `right[ii-1]` (297) | manifold.py:304, geometry.py:189, 234, tv_operations.py:879 |
| `tv_project_t3_onto_tangent_space` :332 | ambient projection of a T3 | same here | | callee changes (t3_linalg) | geometry, manifold, shared_geometry |
| `tv_project_dense_onto_tangent_space` :364 | ambient projection of a dense tensor | inside | same | `right[jj]` → `right[jj-1]` (433-434) | manifold, shared_geometry |
| `_check_lift_lengths` :445 | structural guard | same | | reads `frame[0]` only | the lift pair |
| `_tied_lift_groups` :462 | tied groups of lift factors | same | | | lift pair, utv lift |
| `tv_corewise_lift` :475 | coordinates → raw core directions at `θ` | same (body) | | docstring, doctest (544: `θ = (D, L ++ (Hc[-1],))`) | geometry.py:530 |
| `tv_corewise_lift_transpose` :566 | its adjoint | same (body) | | docstring; doctest builds `y` shaped like `frame[2]` (616): must use `θ`'s shapes | geometry.py:534 |
| `_tangent_stack_split` :642, `_pair_frame_leaves` :656, `_unpair_frame_leaves` :673 | stack plumbing | same | | | |
| `tv_unstack_tangent_stack` :686, `tv_stack_tangent_stack` :699, `tv_unstack_frame_stack` :709, `tv_stack_frame_stack` :729 | `K` and `C` stack plumbing | same | | checked with `d-1` and empty stores | manifold.py |
| `tv_gauge_residual` :749 | gauge defect | signature | `(frame, variations)` | `left[:-1]` → `left` (825); `scale=` goes (SPEC §4) | manifold.py:673, sharing doctest |
| `_check_gauge_scale_shape` :831 | guard for `scale=` | leaves | SPEC §9 (recorded gauge scale) | | tv, utv gauge residuals |
| `tv_retract` :848 | metric-projection retraction | signature | `(frame, centers, variations, shared_data=None)` | §4 | manifold.py:1302, shared_geometry.py:339, geometry.py:367-368 |

### ufv_conversions.py

| today | what it is | fate | under the design | what changes | callers |
|---|---|---|---|---|---|
| `_pad_stack` :32 | pad and stack ragged cores | inside | same | handle an empty list (`d = 1` stores) | converters |
| `_broadcast_ranks_over_stack` :50 | ranks over `C` | same | | accepts `d-1` | converters |
| `ut3_orthogonal_representations` :60 | uniform base point | signature | `(data, already_left_orthogonal=False) -> (frame_data, (Vc_sc, Hc_sc))` | §2, §9; `squash_tails` goes; masks `d-1` | 8 (fitting, geometry, frontend) |
| `ut3_corewise_frame` :122 | uniform `dπ` frame | inside | `(B, G, G[:-1], G[1:], shape, (tk, tk, tt[1:-1], tt[1:-1]))` | G9 | fitting.py:978, uniform_manifold.py:1180 |
| `ut3frame_to_t3frame` :141 | uniform frame → ragged | inside | same | §9: three loops | 3 |
| `t3frame_to_ut3frame` :197 | ragged frame → uniform | inside | same | `d-1` ranks (233-234), default widths | 2 |
| `ut3variations_to_t3variations` :259, `t3variations_to_ut3variations` :308 | coordinate converters with masks | signature | take the frame's slot masks instead of carrying their own (G3) | | sampling_variables.py, frontend |
| `t3frameweights_to_ut3frameweights` :362, `ut3frameweights_to_t3frameweights` :407 | experimental weights | moves | | | frontend |

### ufv_masking.py

| today | what it is | fate | under the design | what changes | callers |
|---|---|---|---|---|---|
| `ufv_variation_masks` :27 | slot masks of a frame | inside | same | §9: `concat([bnd, lm])`, `concat([rm, bnd])` | 8 |
| `ufv_frame_widths` :40 | padded widths | same | | | 3 |
| `ufv_make_frame_masks` :64 | prefix masks from ranks | inside | same | `d-1` left/right (comments 67-68, 76-77) | 6 |
| `ufv_apply_frame_masks` :89 | zero a frame's padding | inside | same | §9 table | 15 |
| `ufv_apply_variations_masks` :146 | zero coordinates' padding | signature | masks from the frame (G3) | | 14 |
| `ufv_variation_masks_over_stack` :195, `_masks_over_stack` :209 | masks over `K` | same | | | 4, 3 |

### ufv_operations.py

| today | what it is | fate | under the design | what changes | callers |
|---|---|---|---|---|---|
| `UT3FrameWeightsData` :65 | weights type | moves (experimental) | | | |
| `N_MASKS` :68 | four masks | same | | | |
| `ufv_variation_shapes` :72 | uniform slot shapes | inside | same | read `rL`, `rR` off `up_sc` | geometry.py:151, 761, ufv_operations.py:427 |
| `ufv_leaf_structure` :99, `_first_data_leaf` :112 | tree plumbing | same | | | 6, 3 |
| `ufv_unstack_axes` :120, `ufv_stack_axes` :146, `ufv_unstack` :175, `ufv_stack` :189 | uniform stack plumbing | same for frames | | for coordinates the mask half goes (G3) | 3, 2, 3, 4 |
| `ufv_variations_sum_stack` :198 | sum of a `UT3Variations` over stack axes | leaves | SPEC §9 (`UT3Variations` goes); a `K` sum of coordinates is `xnp.sum` over `K` axes (`utv_sum_tangent_stack`); a sum over `C` adds coordinates of different frames and has no meaning | | frontend |
| `ufv_frame_reverse` :228 | frame reversal | same | | | uniform_frame_variations_format.py:415 |
| `ufv_variations_reverse` :245 | coordinates reversal with masks | signature | `(V_sc[::-1], tt_reverse(H_sc))`; masks go (G3) | | frontend |
| `ufv_save` :258, `ufv_load` :266 | `.npz` round trip | same | | for coordinates: no masks | frontend |
| `ufv_frame_orthogonality_residual` :278 | orthonormality defect | inside | same | §9 (302-303) | frontend |
| `_zero_the_padding` :307 | mask by `where` | same | | | |
| `_masked_frame_as_ragged` :319 | masked supercores as ragged | inside | same | `d-1` slices for `L`, `R` (335) | |
| `ufv_frame_consistency_residual` :338 | uniform frame residual | leaves | as the ragged one | | frontend |
| `ufv_centers_consistency_residual` :379 | uniform centers residual | inside | `(frame_data, centers_sc)` | masks centers with slot masks (433) | tests only |
| `ufv_zero_point_frame` :439 | uniform zero-point frame | same (body) | | converters change | geometry.py:956 |
| `_real_rcond` :494, `_real_values` :506 | real-block clip | same | | | lift factors |
| `ufv_lift_factors` :517 | uniform lift factors | signature | `(frame_data, centers_sc, damping, rcond=None)` | §3, §9 | geometry.py:732, ufv_operations.py:709 |
| `_real_group_levels` :627 | real group levels | same | | | |
| `ufv_tied_lift_factors` :647 | uniform tied lift factors | signature | adds `centers_sc` | | geometry.py:734 |
| `ufv_absorb_weights` :719 … `ufv_kronecker_weights` :865 (`ufv_weights_consistent`, `ufv_weights_from_ut3_weights`, `_ufv_map_real_weights`, `ufv_reciprocal_weights`, `ufv_sqrt_weights`, `ufv_concatenate_weights`) | experimental weights | moves | per-slot, unchanged | | frontend |

### utv_operations.py

| today | what it is | fate | under the design | what changes | callers |
|---|---|---|---|---|---|
| `_tangent_stack_split` :58, `_pair_leaves` :73, `_unpair_leaves` :83, `_depth_to_pair` :92 | stack plumbing | same | | | |
| `utv_unstack_tangent_stack` :103, `utv_stack_tangent_stack` :115, `utv_sum_tangent_stack` :160 | `K` plumbing | inside | bare `(V_sc, H_sc)` | the mask half goes (G3) | uniform_manifold.py |
| `utv_unstack_frame_stack` :124, `utv_stack_frame_stack` :143 | `C` plumbing | inside | frame data and bare coordinates | as above | uniform_manifold.py |
| `utv_to_ut3` :188 | doubled-rank UT3 of `Φ_F v` | signature | `(frame_data, variations, shared_data=None)` | §9 | uniform_manifold.py:494, geometry.py:737, utv_operations.py:355 |
| `utv_retract` :333 | uniform retraction | signature | `(frame_data, centers_sc, variations, shared_data=None)` | §4 | 4 |
| `utv_corewise_retract` :380 | `x + v` on the core space | signature | `(point_data, corewise_vector)`; masks are the point's | G9 | uniform_manifold.py:1245 |
| `utv_corewise_inner` :420 | bare coordinate dot | signature | masks given explicitly (G4) | | 5 |
| `utv_orthogonal_gauge_projection` :449 | uniform Riesz map | inside | same | §9 | 5 |
| `_utv_oblique_gauge_step` :486 | scan body | inside | carry = correction for the next slot | G10, H33 | |
| `utv_oblique_gauge_projection` :500 | uniform gauged form | inside | same | G10, H33 | uniform_manifold.py:1041 |
| `utv_gauge_residual` :537 | uniform gauge defect | signature | no `scale=` | §9 | uniform_manifold.py:472 |
| `utv_project_ut3_onto_tangent_space` :580 | uniform ambient projection | inside | same | 608-609 | uniform_manifold.py |
| `_check_uniform_lift_factors` :626, `_tie_group_slices` :649, `_group_sum` :666 | lift plumbing | same | | `bond_pinvs` keeps `d` slots | |
| `utv_corewise_lift` :673, `utv_corewise_lift_transpose` :734 | uniform lift and adjoint | inside | same | output masks (729-730, 756) | geometry.py:1094, 1100 |
| `ufv_weighted_norm` :760, `ufv_weighted_inner` :791 | experimental | moves | | | uniform_manifold.py |

### sharing.py, ranks.py, stacking.py (frame-related parts)

| today | what it is | fate | under the design | what changes | callers |
|---|---|---|---|---|---|
| `SharedFrameData` sharing.py:453 | the shared companion | same | | | |
| `fv_shared_frame_data` :485 | companion from a frame | signature | `(frame, centers, groups)` | §8 | shared_geometry.py:213, geometry.py:353, sharing.py:1025 |
| `fv_share_tucker_variations` :574, `_tied_filter` :647, `_tied_filtered_solve` :667, `_tied_filtered_solve_transpose` :690, `fv_tied_ambient_directions` :708, `fv_share_tucker_variations_corewise` :811, `fv_tied_variations_residual` :846 | tied projections on coordinates | same | | doctest at 619-621 | tv ops, geometry |
| `fv_tied_lift_factors` :728 | tied lift factors | signature | adds `centers` | | geometry.py:233 |
| `ufv_shared_frame_data` :997 | uniform companion | signature | `(frame_data, centers_sc, groups)` | §8 | shared_geometry.py:212, geometry.py:899 |
| `ufv_share_tucker_variations` :1028, `ufv_share_tucker_variations_corewise` :1048, `ufv_tied_variations_residual` :1062 | uniform tied passes | signature | bare coordinates, masks from the frame or the point (G3) | | shared_geometry, geometry |
| `compute_orthogonal_representation_ranks` ranks.py:609 | the ranks the sweep produces | signature | `-> (down d, up d, left d-1, right d-1)` | §10 | 13 (padded frames ×10, geometry.py:477, ufv_conversions.py:111) |
| `frame_has_minimal_ranks` ranks.py:725 | structural minimality of a frame | inside | `left_ranks`, `right_ranks` of length `d-1` | pad with 1s for `compute_minimal_ranks` | frame_variations_format.py:432 |
| `stacking.*` | generic tree stacking | same | | checked with `d-1` and empty stores | |

---

## 12. Gaps and conflicts

**G1. `d = 1`: the left and right stores are empty.** The SPEC does not mention `d = 1`. Today every store has `d ≥ 1`
cores; under the design a `d = 1` frame is `(D, U, (), ())`, and the uniform `L_sc`, `R_sc` have zero slices. What
breaks: the ragged zipper over an empty tuple fails to unpack (`Zf, (ZZ_first,) = xscan(...)`, tt_operations.py:191;
checked: `ragged_scan` returns `()` for length 0); `t3frame_to_ut3frame` takes `max` of an empty rank list and
`xnp.stack([])` (233-247); `ufv_frame_orthogonality_residual` would take a max over an empty axis without its guard;
`t3_linalg._inner_product_frame_transpose`'s `d = 1` branch reads `left[0].shape[-3]`, `right[0].shape[-1]`
(t3_linalg.py:741-742); any read of padded widths off `left_sc`/`right_sc` needs the zero-slice supercore to exist.
`utv_to_ut3` already refuses `d < 2` (README row 5). Options: (a) read every bond width off `U` (it has `d` cores and
both legs) and guard each scan over a `d-1` store; (b) declare `d = 1` unsupported in the uniform layer as today's
`utv_to_ut3` does, and support it in the ragged one. Recommend (a) for reads and a `d = 1` test per layer. Without
that, `d = 1` breaks in many places at once. Cost to reverse: none; it is test coverage.

**G2. A wrong index on a `d-1` store fails silently in four ways.** (i) At `d = 2` a store has one slice, and both
`einsum` and `contract` broadcast a size-1 `d` label against a `d`-slice supercore (checked: `(1,…)` with `(2,…)`
gives `(2,…)` in numpy, jax and `contract`). (ii) `numpy_scan`/`ragged_scan` run for `len(xs[0])` steps and silently
drop the extra slices of the other inputs, while `jax.lax.scan` raises: numpy and jax disagree. (iii) Python `zip`
truncates, so a leftover `zip(left[:-1], H[:-1])` silently skips the last real left core. (iv) The SPEC's notation
`rL[−1] = 1` for the left boundary is Python's last element if written literally. Recommend: tests at `d = 2` *and*
`d ≥ 3` for every uniform function touched; scans built with an explicit length check; avoid the `rL[−1]` notation in
code comments. Cost: test time only.

**G3. Uniform coordinates and their masks (SPEC §6 versus §4).** SPEC §6 says coordinates are plain supercores whose
masks are the frame's, and `UT3VariationsMasks` goes. Every backend `utv_*`/`ufv_*` function today takes
`variations_data = (V_sc, H_sc, shape, masks)` and masks it with its *own* masks. SPEC §4 keeps "the argument name
`variations`" but does not say whether the backend uniform coordinates lose their masks. Affected: about 20 functions
(the coordinate converters, `ufv_apply_variations_masks`, the stack, sum and reverse plumbing, the uniform tied passes,
every `utv_*`). Options: (a) the backend takes bare `(V_sc, H_sc)` plus the frame (or the slot masks), as the backend
geometry already does; (b) the backend keeps the 4-tuple and the frontend builds it from the frame. Recommend (a): one
source of masks, and the "same masks" check becomes "same frame". Cost to reverse: a mechanical signature change in
either direction.

**G4. `utv_corewise_inner` serves two masks** (follows from G3). Manifold coordinates are masked with the frame's
slot masks; corewise vectors with the point's `(tucker, tt)` masks. Today both are carried by the variations. Under
(a) the function needs its masks given explicitly, or two thin callers. Recommend explicit masks.

**G5. The centers residual's reference and its `None` families.** Today either family may be `None` (517-518), and the
reference point is `T(D, L_lib)`, which carries the point. Under the design the reference needs `Hc[d-1]`, so
`Hc = None` leaves nothing to compare against. The only `Vc`-only use was the engine's `Vc=` route, which SPEC §5
replaces by `centers=`. Options: (a) require `Hc`, keep `Vc` optional ("check the Tucker centers too"); (b) require
both; (c) take as reference the point the caller supplies. Recommend (a): no capability lost, and the reference is the
point `to_t3` returns. Cost: low.

**G6. Center factors: local formula or zipper.** The SPEC says these "take the centers". Two exact options on a
consistent base point **[checked 2]**: (a) local, `T_e = <L_e, Hc_e>`, `S_i^T = <U_i, Hc_i>`: no sweep, `O(d)`
independent contractions, vectorizes over `d` in the uniform layer; (b) zipper of `L[1:] ++ (Hc[d-1],)` against `R`:
uses only the last TT center, so the lift is exact for the parametrization `θ = (D, L ++ (Hc[d-1],))` even if the
other centers drift. Today's docstrings (fv_operations.py:802-804; sharing.py:498-505) stress that the zipper is
"consistent with the stored `U`/`R` whatever built the frame". With centers from the same sweep (or zero-padded with
the frame, rank continuation), (a) is exactly as consistent. Recommend (a), documenting that the factors are as good
as the centers, with the base point's `consistency_residual` as the check. Cost to reverse: one function body.

**G7. `already_left_orthogonal=True` and the forced squash.** With squashing unconditional, a left-orthogonal input
with tails loses its orthonormality when its left tail is summed (§2). Options: a structural check that the input's
boundary ranks are 1 (it raises in every mode, as a structural problem should), or document it. Recommend the check.
Cost: trivial.

**G8. `fv_variation_shapes` should read the up core.** Not a conflict, but the design makes the slot legs available
in one place with no shift: `U[i]` has exactly the legs of `H[i]`. Reading them off `L`/`R` needs a boundary case at
both ends. Recommend `U` (and `up_sc` in the uniform twin). The docstring's warning about `shape[-3]` versus
`shape[-1]` (ufv_operations.py:87-90) then disappears.

**G9. The corewise frame no longer fits the four-store layout unchanged, and `utv_corewise_retract` reads one.**
SPEC §3.6 keeps `t3_corewise_frame` "for anyone who wants the general tangent formulas on a four-store frame". With
`d-1` stores it becomes `(B, G, G[:-1], G[1:])`. Its first `U = G[0]` has left leg `r_0`, and the design's
boundary rule (size 1) is violated by a point with tails. The ragged tangent formula is still correct with tails (they
are summed), but the uniform frame stores no boundary mask, so a tailed corewise frame cannot be represented
uniformly. Options: (a) `t3_corewise_frame` squashes tails first, which changes the parametrization (`dπ` at the
squashed cores); (b) it requires boundary 1 and raises otherwise; (c) the ragged one allows tails and the uniform one
requires 1. Recommend (b): structural, explicit. `utv_corewise_retract` (380) reads `frame_data[2]` as `G`; under the
new layout that slot holds `G[:-1]`. It must take the uniform point, which is what SPEC §3.5 (`COREWISE.retract(x,
v)`) says anyway. The lift doctests (tv_operations.py:544, sharing.py:791) build `t3_corewise_frame((D, L))`; they
become `t3_corewise_frame((D, L ++ (Hc[-1],)))`.

**G10. The oblique projection's uniform scan has to be restated, not re-indexed.** Today's scan zips
`(L_sc[i], R_sc[i], H[i])` over `d` slices and applies the incoming correction `X_{i-1} R_lib[i]` at step `i`. With
`R[e]` at site `e+1` the natural pairing is `(L[e], R[e], H[e])` for `e = 0..d-2`, with the carry being the correction
`X_e R[e]` for slot `e+1` and the last slot `H[d-1] + carry` outside the scan. **[checked 4]** for the restated ragged
loop. It is a small change with off-by-one risk; it is H33.

**G11. Ranks: length `d-1` or `d+1`.** `compute_orthogonal_representation_ranks` could keep returning `d+1` bonds with
fixed 1s (callers unchanged) or return `d-1` to match `T3Frame.left_ranks` (SPEC §3.1). Recommend `d-1`: one meaning
for "left ranks" across the library. Cost: about 13 call sites in the padded-frame lanes pad with `(1,)…(1,)` where
they build `U` shapes or slot masks. Note: the boundary entries carry no information (always 1); they are used only
as structure.

**G12. A naming gap, small.** The slot masks need one name. `ufv_variation_masks` already is that function, and the
rename slice will rename it. No new name proposed. The boundary mask is one `prefix_mask` call and needs no name.

**G13. Pass-through and the boundary rule (README row 3).** Correct with no change under the rule (§9). Whether to add
a free structural check (host masks) that the boundary has one real slot is the maintainer's call: CLAUDE.md
reserves new padding guards to him.

---

## 13. Indexing hazards

Numbered H1..H40 plus the general hazards H-A..H-D. "Today" is what the index means now; "Must become" is the new form.

| # | file:line | Today | Must become |
|---|---|---|---|
| H-A | every uniform `einsum`/`contract` with a leading `d` label over a store | `d` slices on both sides | `d-1` against `ttv[:-1]` (or `[1:]`); **silent broadcast at `d = 2`** (G2) |
| H-B | every `xscan` over a store with a `d`-slice partner | equal lengths | numpy truncates silently, jax raises (G2) |
| H-C | every ragged `zip` of a store with a `d`-tuple | `zip(left[:-1], H[:-1])` | `zip(left, H[:-1])`; a leftover `[:-1]` drops `L[d-2]` silently |
| H-D | every read of a width off `left[0]`, `right[0]`, `left_sc`, `right_sc` | exists for `d ≥ 1` | empty at `d = 1` (G1): read off `U` |
| H1 | fv_conversions.py:96 | `left[:ii]`: sites `0..ii-1` | same (`L[e]` at site `e`) |
| H2 | fv_conversions.py:98, 114 | `right[ii+1:]`: sites `ii+1..d-1` | `right[ii:]` |
| H3 | fv_conversions.py:262 | returns `L_lib`, `R_lib` (`d` each) | `left_tt_cores[:-1]`, `right_tt_cores[1:]` (ragged tuples and uniform supercores alike) |
| H4 | fv_conversions.py:199-212, 241-256 | `d+1` bond recurrences of the sweeps | unchanged (they cover the full chain); only the output is sliced |
| H5 | fv_operations.py:111 | `left[i].shape[-3]`, `right[i].shape[-1]` = slot `i` legs | `up[i].shape[-3]`, `up[i].shape[-1]` |
| H6 | fv_operations.py:223-228 | `L[ii]`, `ii < d-1`; `R[ii]`, `ii ≥ 1` | all `L[e]`, all `R[e]`, `range(d-1)` each |
| H7 | fv_operations.py:415, 427, 428, 432 | `L_absorbed` (`d`), `R_absorbed[ii+1:]` | `L_absorbed ++ (Hc[d-1] absorbed,)`; right part `R_absorbed[ii:]` |
| H8 | fv_operations.py:742-743, 762-765 | `left[i]`, `right[i]` for `i` in `range(d)`, exempting `i = d-1` / `i = 0` | separate loops over `e in range(d-1)`; `right[e]` is the core at site `e+1` (the error message's mode index must say `e+1`) |
| H9 | fv_operations.py:841-846 | zipper `len d+1`; `ZZ[ii+1]` | gone (local formulas), or zipper of `L[1:] ++ (Hc[-1],)` against `R`, `len d`, `T_e = Z[e]` |
| H10 | tv_operations.py:126 | `left[:-1]` | `left` |
| H11 | tv_operations.py:190-196 | `L = left[ii]`, `R = right[ii+1]` | `R = right[ii]` |
| H12 | tv_operations.py:278, 320-322 | `left[0]` (`d = 1`), `left[-1]`: the shift | removed |
| H13 | tv_operations.py:296-297 | `left[ii]`, `right[ii]`, `1 ≤ ii ≤ d-2` | `left[ii]`, `right[ii-1]` |
| H14 | tv_operations.py:317 | `right[-1]` = site `d-1` | same expression (`R[d-2]`); `ttv[-1:] + Hc_sc[-1:]` sliced before adding in the uniform twin |
| H15 | tv_operations.py:412-418 | `left[ii]`, `ii ≤ d-2` | same |
| H16 | tv_operations.py:428-434 | `right[jj]`, `jj = d-1..ii+1` | `right[jj-1]` |
| H17 | tv_operations.py:825 | `zip(left[:-1], H[:-1])` | `zip(left, H[:-1])` |
| H18 | tv_operations.py:881 | `(L.shape[-3] for all d) + (L[-1].shape[-1],)` | `(1,) + (L.shape[-1] for L in left) + (1,)` |
| H19 | ufv_masking.py:37 | `lm[:-1]`, `rm[1:]` (`d+1` → `d`) | `concat([bnd, lm])`, `concat([rm, bnd])` |
| H20 | ufv_masking.py:127-138 | one `DM_t` (`d`) for `L` and `R`; `LM_l/LM_r/RM_l/RM_r` sliced from `d+1` | §9 table: `U` with slot masks; `L` with `slot_left[:-1]`, `dm[:-1]`, `lm`; `R` with `rm`, `dm[1:]`, `slot_right[1:]` |
| H21 | ufv_conversions.py:111-118 | `d+1` frame masks; variation masks shifted | `d-1` masks; slot masks from H19 |
| H22 | ufv_conversions.py:170-182 | one loop `ind < d`; `frame_left_mask[ind]`, `[ind+1]` | three loops (§9) |
| H23 | ufv_conversions.py:233-234 | `(G.shape[-3] …) + (G[-1].shape[-1],)`, `d+1` | `(G.shape[-1] for left)`, `(G.shape[-3] for right)`, `d-1` |
| H24 | ufv_operations.py:95 | `left_sc.shape[-1]`, `right_sc.shape[-1]` | `up_sc.shape[-3]`, `up_sc.shape[-1]` |
| H25 | ufv_operations.py:302-303 | `mleft[:-1]`, `lm[1:-1]`, `mright[1:]`, `rm[1:-1]` | `mleft`, `lm`, `mright`, `rm`; keep `if d > 1` |
| H26 | ufv_operations.py:335 | `range(d)` for all four stores | `range(d-1)` for `L`, `R` |
| H27 | ufv_operations.py:595-617 | zipper over `d` slices, `Z_sc = ZZ[1:]`, `bonds = Z_sc[:-1]`, `left_mask[1:-1]`, `right_mask[1:-1]` | `T_sc = contract(L_sc, Hc_sc[:-1])`; masks `lm`, `rm`; the boundary pass-through slot appended as now |
| H28 | ufv_operations.py:486 | `rL=left_sc.shape[-1]`, `rR=right_sc.shape[-1]` | `up_sc.shape[-3]`, `up_sc.shape[-1]` |
| H29 | utv_operations.py:278-304 | `L[:1]`, `L[1:-1]`, `R[1:-1]`, `R[-1:]`, `L[-1:]` | `L_sc[:1]`, `L_sc[1:]`, `R_sc[:-1]`, `R_sc[-1:]`; `L[-1:]` gone |
| H30 | utv_operations.py:363, 377 | `frame_left_mask.sum(-1)` (`d+1`); `frame_data[2].shape[-1]` | `concat([1], lm.sum(-1), [1])`; `up_sc.shape[-3]` |
| H31 | utv_operations.py:398, 400, 414 | `frame_data[2]` = `G`; `frame_left_mask` = `tt_mask` | the point's `G_sc` and `tt_mask` (G9) |
| H32 | utv_operations.py:473-475 | gram over `d` slices, keep `[:-1]` | gram of `L_sc` with `ttv[:-1]` |
| H33 | utv_operations.py:531-532 | scan `(left_sc, right_sc, ttv)`, `d` steps; `R_sc[i]` used at step `i` | scan `(L_sc, R_sc, ttv[:-1])`, `d-1` steps; carry = `X_e R_sc[e]`; last slot outside (G10) |
| H34 | utv_operations.py:565, 576 | gram over `d`, `dev_tt[:-1]` | gram with `ttv[:-1]`, `dev_tt` whole |
| H35 | utv_operations.py:608-609 | `left_sc[:-1]`, `right_sc[1:]` | `left_sc`, `right_sc` |
| H36 | utv_operations.py:729-730 | output masks `(down, left)`, `left` = `d+1` | `(dm, concat([bnd], lm, [bnd]))` |
| H37 | sharing.py:553 | `fv_center_factors(frame)` → `HH` | `Hc` from the input |
| H38 | ranks.py:660-674 | returns `left`, `right` of `d+1` | `left[1:-1]`, `right[1:-1]` |
| H39 | ranks.py:744, 752 | `d+1` left/right; `compute_minimal_ranks(..., left_ranks)` | `d-1`; `(1,)+left+(1,)` |
| H40 | doctests: fv_operations.py:699, 702; tv_operations.py:544, 616; sharing.py:619-621, 791; ufv_operations.py:372, 580 | read `left[d-1]`, `frame[2]` as TT shapes, `right_sc[:1]` as "the first right core", `bond_pinvs[2]` | rewrite each; `frame[2]` no longer has `d` cores |

Count: **40 numbered sites plus 4 general patterns.** H-A, H-B and H-C fail silently. H33 (the oblique scan) and H7
(the centers residual) need thought; the rest are mechanical once the rule "`R[e]` is at site `e+1`" is applied.

---

## 14. Size

Lane code is about 7,100 lines in total (counted with docstrings). Estimated changes:

| Part | Lines of code | Kind |
|---|---|---|
| `t3_orthogonal_representations` (both layers) | ~25 | mechanical |
| center and lift factors, ragged and uniform; sharing companions | ~50 | thought: G6, and the factors' signatures |
| consistency residuals (merge, new reference) | ~40 | thought: G5, H7 |
| `tv_to_t3` / `utv_to_ut3` / both retractions | ~45 | mechanical with care (H13, H14, H29, H30) |
| gauge projections and residuals, ambient projections | ~35 | mechanical except the uniform oblique scan (~15, thought) |
| masks: `ufv_masking`, converters, `_masked_frame_as_ragged` | ~90 | mechanical but dense with indices (H19-H23) |
| zero point, reverse, shapes, orthogonality residuals | ~30 | mechanical |
| ranks | ~15 | mechanical |
| G3 (bare uniform coordinates), if taken | ~150 across ~20 functions | mechanical signature work; a decision first |
| docstrings, signature comments, doctests (about 40 doctests and ~120 signature-comment lines mention `len=d` stores, `include_shift`, carriers or `d+1` masks) | ~350 | mechanical, but the doctests are tests: each must be re-run |

Roughly **330 lines of code without G3, ~480 with it, plus ~350 lines of documentation.** The parts that need
thought are small: G1 (`d = 1`), G5, G6, G9, G10 and the test plan for G2 (each touched uniform function at `d = 2` and
`d ≥ 3`, numpy and jax).
