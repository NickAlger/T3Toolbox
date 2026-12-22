# Glossary rows waiting on the math notes, and other deferred rows of the 2026-11-15 docs pass

Copied on 2026-12-20 from `dev/glossary_naming_decisions_status.md` (the rows marked "deferred") and, for each, the row of
the work list it refers to in `dev/glossary_naming_decisions.md`. Both files are now in
`dev/archive/glossary_docs_pass_2026-11-15/`. 69 rows. Of these, 62 are math-note rows, each waiting for its `.tex` note's
next rebuild (a `.tex`-only edit would leave the committed PDF disagreeing); 7 were fixed by hand in `51782061` and are
still marked deferred. Names in these rows predate the sampling refactor and the redesign of frames and tangents, so a rebuild
may need more than these rows. The removal of the `'cone'` reference on 2026-12-20 changes what `padded_frame_cone.tex`
describes.

Also owed, from `08_ROADMAP.md` §5g item 49: `docs/padded_frame_cone.tex` line 51 says `\author{T3Toolbox 2026.4.0}`;
`docs/pad_safe_svd.tex` lines 29 and 336 cite `dev/review_2026-08-22/` (now under `dev/archive/`).

## `docs/frame_variations.md`

| list | line | item | status | note |
|---|---|---|---|---|
| 201 | 83 | M/U | deferred | inside a store-rename hand-rewritten block (K12 verbatim); left for the maintainer per the session. severity wording. docs/frame_variations.md:119, table DOC-FV-0080: "`nᵢ × (rᵢ·rᵢ₊₁)` unfolding, rows orthonormal" -> "`nᵢ × (rᵢ·rᵢ₊₁)` matricization, rows orthonormal" (the mode leg against both bonds is a matricization) |

Work-list rows (`glossary_naming_decisions.md`, by line):

- line 201: | 83 | § Four rank stores — and why excess rank is inert | M/U | "`nᵢ × (rᵢ·rᵢ₊₁)` unfolding, rows orthonormal" | "`nᵢ × (rᵢ·rᵢ₊₁)` matricization, rows orthonormal" |

## `t3toolbox/frame_variations_format.py`

| list | line | item | status | note |
|---|---|---|---|---|
| 873 | 73 | E17 | deferred | inside a store-rename hand-rewritten block (K12 verbatim); left for the maintainer per the session. severity mathematical (a wrong width at a slack frame; nDi = ni only at a minimal frame). frame_variations_format.py:74, FVF-0071: "elm_shape=(rLi, ni, rL(i+1))" -> "elm_shape=(rLi, nDi, rL(i+1))" |
| 874 | 74 | E17 | deferred | inside a store-rename hand-rewritten block (K12 verbatim); left for the maintainer per the session. severity mathematical (as L873). frame_variations_format.py:75, FVF-0071: "elm_shape=(rRi, ni, rR(i+1))" -> "elm_shape=(rRi, nDi, rR(i+1))" |
| 875 | 78 | E17 | deferred | inside a store-rename hand-rewritten block (K12 verbatim); left for the maintainer per the session. severity mathematical (off-by-one bond: fv_variation_shapes reads right[i].shape[-1] = rR(i+1)). frame_variations_format.py:79, FVF-0077: "elm_shape=(rLi, nDi, rRi)" -> "elm_shape=(rLi, nDi, rR(i+1))" |
| 877 | 93 | E17 | deferred | inside a store-rename hand-rewritten block (K12 verbatim); left for the maintainer per the session. severity typo (0-based diagram, its neighbours read nD(d-1), N(d-1)). frame_variations_format.py:94, FVF-0088, the last label: "Dd" -> "D(d-1)" at the same column 48 (nothing to its right moves) |
| 879 | 105 | E17 | deferred | inside a store-rename hand-rewritten block (K12 verbatim); left for the maintainer per the session. severity typo, plus a one-column misalignment. frame_variations_format.py:106, FVF-0100: "Dd" (col 49) -> "D(d-1)" starting at col 48, the edge's column (the line becomes 17 spaces, "D0", 7 spaces, "(V1)", 18 spaces, "D(d-1)") |
| 884 | 355 | N4 | deferred | inside a store-rename hand-rewritten block (K12 verbatim); left for the maintainer per the session. severity wording (a retired alias). frame_variations_format.py:356, FVF-0354: "- up/outer U_i (all i):     ``einsum(...)``" -> "- up U_i (all i):           ``einsum(...)``" (11 spaces, so ``einsum stays at column 40 with its block) |

Work-list rows (`glossary_naming_decisions.md`, by line):

- line 873: | 73 | `T3Frame` | E17 | "left_tt_cores = (L0, ..., L(d-1)), elm_shape=(rLi, ni, rL(i+1))" | "elm_shape=(rLi, nDi, rL(i+1))" |
- line 874: | 74 | `T3Frame` | E17 | "right_tt_cores = (R0, ..., R(d-1)), elm_shape=(rRi, ni, rR(i+1))" | "elm_shape=(rRi, nDi, rR(i+1))" |
- line 875: | 78 | `T3Frame` | E17 | "tt_variations = (H0, ..., H(d-1)), elm_shape=(rLi, nDi, rRi)" | "elm_shape=(rLi, nDi, rR(i+1))" (`fv_variation_shapes` reads `right[i].shape[-1]`) |
- line 877: | 93 | `T3Frame` | E17 | diagram label "Dd" (the store rename's §4A block relabelled the Tucker core) | "D(d-1)" |
- line 879: | 105 | `T3Frame` | E17 | diagram label "Dd" (the store rename's §4A block relabelled the Tucker core) | "D(d-1)" |
- line 884: | 355 | `is_orthogonal` | N4 | "up/outer U_i (all i):     ``einsum('...iaj,...ibj->...ab', U, U) = I``" (the rename swapped the word and the letters) | "up U_i (all i):     ``einsum('...iaj,...ibj->...ab', U, U) = I``" |

## `docs/exact_hessian_two_hole.tex`

| list | line | item | status | note |
|---|---|---|---|---|
| 1091 | 148 | N1 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1092 | 290 | M/U | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1093 | 291 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1094 | 293 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1095 | 301 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1096 | 335 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1097 | 391 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1098 | 393 | N7 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1099 | 397 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1100 | 402 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1101 | 442 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1102 | 544 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1103 | 547 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1104 | 558 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing -- and this row sits inside a fenced equation line (K11/K12) |
| 1105 | 569 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1106 | 587 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1107 | 601 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1108 | 620 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1109 | 677 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1110 | 689 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1111 | 690 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1112 | 712 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1113 | 750 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing -- and this row sits inside a fenced equation line (K11/K12) |
| 1114 | 771 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1115 | 846 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1116 | 849 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1117 | 880 | N7 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1118 | 885 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1119 | 911 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1120 | 933 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1121 | 936 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1122 | 950 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1123 | 995 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1124 | 997 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1125 | 1009 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1126 | 1034 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1127 | 1040 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |

Work-list rows (`glossary_naming_decisions.md`, by line):

- line 1091: | 148 | § Setup and notation | N1 | "sample stack" | "probe stack" |
- line 1092: | 290 | § The Lagrangian form, and the two levels | M/U | "Eckart--Young for one unfolding" | "Eckart--Young for one matricization or unfolding" |
- line 1093: | 291 | § The Lagrangian form, and the two levels | E6 | ``` the argument but on measurement: $252.85288420$ vs $252.85288182$ (design-plan check F6), the ``` | ``` the argument but on measurement: $252.85288420$ vs $252.85288182$, the ``` |
- line 1094: | 293 | § The Lagrangian form, and the two levels | E6 | ``` retraction's finite-difference ratios $4.0$ and $4.25$ ($O(h^2)$, F14), and $3.7\times10^{-6}$ here (check C8a, ``` | ``` retraction's finite-difference ratios $4.0$ and $4.25$ ($O(h^2)$), and $3.7\times10^{-6}$ here (the remainder of the parenthesis without "check C8a,") ``` |
- line 1095: | 301 | § The lift | E6 | ``` recomputes them by contraction only (\code{fv_center_factors}; I-1: never stored on the frame, never re-SVD'd): ``` | ``` recomputes them by contraction only (\code{fv_center_factors}; never stored on the frame, never re-SVD'd): ``` |
- line 1096: | 335 | § The lift | E6 | ``` an exact one-sided inverse (checks C2a--c, F2/F3). Only a hand-built frame with a wide $T_i$ would give a ``` | ``` an exact one-sided inverse. Only a hand-built frame with a wide $T_i$ would give a ``` |
- line 1097: | 391 | § The lift | E6 | ``` $f_\eps\le1/(2\eps)$ (check C4a), $f_\eps\approx1/\sigma$ for $\sigma\gg\eps$, $\approx\sigma/\eps^2$ below; the ``` | ``` $f_\eps\le1/(2\eps)$, $f_\eps\approx1/\sigma$ for $\sigma\gg\eps$, $\approx\sigma/\eps^2$ below; the ``` |
- line 1098: | 393 | § The lift | N7 | "continuation restart" | "warm start (zero-padded)" |
- line 1099: | 397 | § The lift | E6 | ``` the computation only through the traced leaf \code{LiftFactors.eps}, so a new damping never recompiles (I-22). ``` | ``` the computation only through the traced leaf \code{LiftFactors.eps}, so a new damping never recompiles. ``` |
- line 1100: | 402 | § The lift | E6 | ``` (check C3). The Hessian applies $\Pi$ outside. ``` | ``` The Hessian applies $\Pi$ outside. (drop "(check C3).") ``` |
- line 1101: | 442 | § The Newton system | E6 | ``` (bit-identical to Gauss--Newton's, check C14c) and \code{curvature_precompute}. The per-step overhead is the ``` | ``` (bit-identical to Gauss--Newton's) and \code{curvature_precompute}. The per-step overhead is the ``` |
- line 1102: | 544 | § Two holes: the product rule of the one-hole sweep | E6 | ``` involves neither. The default is \emph{recompute} (I-11): $\xi,\mu$ are reused from the model's sweep (identical at ``` | ``` involves neither. The default is \emph{recompute}: $\xi,\mu$ are reused from the model's sweep (identical at ``` |
- line 1103: | 547 | § Two holes: the product rule of the one-hole sweep | E6 | ``` $T$/$S$ transform of the manifold one, $\nu_c=T\nu$, $\eta_c=S\eta$ --- F16 --- which a deferred ``store'' ``` | ``` $T$/$S$ transform of the manifold one, $\nu_c=T\nu$, $\eta_c=S\eta$, which a deferred ``store'' ``` |
- line 1104: | 558 | § Two holes: the product rule of the one-hole sweep | E6 | ``` $B^\T$ summing the gradient blocks where $\th$'s cores sit. This one-hole-only identity (check C9b, $3.4\times10^{-16}$) ``` | ``` $B^\T$ summing the gradient blocks where $\th$'s cores sit. This one-hole-only identity ($3.4\times10^{-16}$) ``` |
- line 1105: | 569 | § Two-index jets and the recurrence-only rule | E6 | ``` kernels spawns three dotted products with the same order wiring. Layout: \emph{companion arrays} (I-10) --- ``` | ``` kernels spawns three dotted products with the same order wiring. Layout: \emph{companion arrays} --- ``` |
- line 1106: | 587 | § Two-index jets and the recurrence-only rule | E6 | ``` (\code{_inverse_factorials} supplies $1/r!$). \textbf{The recurrence-only rule} (I-33): every production kernel is one ``` | ``` (\code{_inverse_factorials} supplies $1/r!$). \textbf{The recurrence-only rule}: every production kernel is one ``` |
- line 1107: | 601 | § Two-index jets and the recurrence-only rule | E6 | ``` (\code{_adj_tilde_tangent_step}; check C10d): ``` | ``` (\code{_adj_tilde_tangent_step}): ``` |
- line 1108: | 620 | § Two-index jets and the recurrence-only rule | E6 | ``` $d(\mu G)=\dot\mu G+\mu\dot G$, $d(G\nu)=\dot G\nu+G\dot\nu$ (\code{_dxi_tilde_tangent_order_step}; check C10e). ``` | ``` $d(\mu G)=\dot\mu G+\mu\dot G$, $d(G\nu)=\dot G\nu+G\dot\nu$ (\code{_dxi_tilde_tangent_order_step}). ``` |
- line 1109: | 677 | § The assembly, factored by the product rule | E6 | ``` apply / entries (below). (F33 measured the planned six-final factored jet form $1.4$--$2.0\times$ faster on that ``` | ``` apply / entries (below). (A measurement put the planned six-final factored jet form $1.4$--$2.0\times$ faster on that ``` |
- line 1110: | 689 | § The assembly, factored by the product rule | E6 | ``` $\dot E_2=\dot\xi\otimes\nu+\xi\otimes\dot\nu$: four $\mathtt W$-summed finals (check C11c). Any pairing of the three ``` | ``` $\dot E_2=\dot\xi\otimes\nu+\xi\otimes\dot\nu$: four $\mathtt W$-summed finals. Any pairing of the three ``` |
- line 1111: | 690 | § The assembly, factored by the product rule | E6 | ``` groups into two intermediates gives four; slice S3's dense form paired the $\tilde\tau$ and $\ddet$ groups through ``` | ``` groups into two intermediates gives four; an earlier dense form paired the $\tilde\tau$ and $\ddet$ groups through ``` |
- line 1112: | 712 | § The assembly, factored by the product rule | E6 | ``` C11a: equal to the nine-term dense binomial form to $6.3\times10^{-16}$). Apply/entries have one group, so ``` | ``` equal to the nine-term dense binomial form to $6.3\times10^{-16}$). Apply/entries have one group, so ``` |
- line 1113: | 750 | § The assembly, factored by the product rule | E6 | ``` \State undotted: $\nu$ re-swept through $G$; $\ddet=Bc$; $\tilde\tau$, $\tilde\sigma$ \Comment{GN kernels, recompute (I-11)} ``` | ``` \State undotted: $\nu$ re-swept through $G$; $\ddet=Bc$; $\tilde\tau$, $\tilde\sigma$ \Comment{GN kernels, recompute} ``` |
- line 1114: | 771 | § The assembly, factored by the product rule | E6 | ``` order $0$ every jet kernel reduces to the plain kind's (check C9d). ``` | ``` order $0$ every jet kernel reduces to the plain kind's. ``` |
- line 1115: | 846 | § The uniform masking rule | E6 | ``` masks are load-bearing, not hygiene (an unmasked $\thh$ corrupts the real block by $2.6\times10^3$; F15, F18). Every ``` | ``` masks are load-bearing, not hygiene (an unmasked $\thh$ corrupts the real block by $2.6\times10^3$). Every ``` |
- line 1116: | 849 | § The uniform masking rule | E6 | ``` \code{self.masks}, which is a strict superset at TT slack (F23) --- runs the mask-free polymorphic kernel, and ``` | ``` \code{self.masks}, which is a strict superset at TT slack --- runs the mask-free polymorphic kernel, and ``` |
- line 1117: | 880 | § Shared (tied) Tucker factors | N7 | "Padded restarts" | "warm start (zero-padded)" |
- line 1118: | 885 | § Shared (tied) Tucker factors | E6 | ``` \code{project}) of the plain one. The shared retraction's second order is measured (F14), not proven. ``` | ``` \code{project}) of the plain one. The shared retraction's second order is measured, not proven. ``` |
- line 1119: | 911 | § The canonical zero-point frame and the Newton reference | E6 | ``` fixes one (I-29): ``` | ``` fixes one: ``` |
- line 1120: | 933 | § The canonical zero-point frame and the Newton reference | E6 | ``` same real blocks, $\le3.9\times10^{-16}$; the 44 ragged/uniform optimizer pairs agree to $3.5\times10^{-12}$, F37). ``` | ``` same real blocks, $\le3.9\times10^{-16}$; the 44 ragged/uniform optimizer pairs agree to $3.5\times10^{-12}$). ``` |
- line 1121: | 936 | § The canonical zero-point frame and the Newton reference | E6 | ``` (F32; Haar seeds 0--5 gave 9.5--24 there). The reference is a \emph{convention} --- a deterministic data-gradient ``` | ``` (Haar seeds 0--5 gave 9.5--24 there). The reference is a \emph{convention} --- a deterministic data-gradient ``` |
- line 1122: | 950 | § The trust region | E6 | ``` \paragraph{One CG body for both step controls} (\code{_cg_body}, I-5). The state carries the radius and a ``` | ``` \paragraph{One CG body for both step controls} (\code{_cg_body}). The state carries the radius and a ``` |
- line 1123: | 995 | § The trust region | E6 | ``` Gauss--Newton Cauchy length whatever the Hessian. Measured (seeded probe-derivative restart, F19): Gauss--Newton ``` | ``` Gauss--Newton Cauchy length whatever the Hessian. Measured (seeded probe-derivative restart): Gauss--Newton ``` |
- line 1124: | 997 | § The trust region | E6 | ``` 0 rejected; the q-quadratic tail $e_{k+1}\le0.92\,e_k^2$ at power 1.0 (F22). ``` | ``` 0 rejected; the q-quadratic tail $e_{k+1}\le0.92\,e_k^2$ at power 1.0. ``` |
- line 1125: | 1009 | § Verification | E6 | the ID-keyed table, lines 1009-1030 | Drop the check-ID column of the verification table (`l` column and the C1--C14 cells; the table becomes two columns). The in-text "check Cxx" citations are dropped by the rows below |
- line 1126: | 1034 | § Verification | E6 | ``` At C8 the point was far from a minimizer: the exact quadratic form was $-5449.96$ against the Gauss--Newton $30.33$, ``` | ``` At the second-order check the point was far from a minimizer: the exact quadratic form was $-5449.96$ against the Gauss--Newton $30.33$, ``` |
- line 1127: | 1040 | § Verification | E6 | ``` (\code{tv_gauge_residual(frame, variations, scale)}, I-38). Measurements: ``` | ``` (\code{tv_gauge_residual(frame, variations, scale)}). Measurements: ``` |

## `docs/pad_safe_svd.tex`

| list | line | item | status | note |
|---|---|---|---|---|
| 1133 | 29 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1134 | 77 | M/U | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1135 | 90 | M/U | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1136 | 106 | N7 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1137 | 113 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1138 | 126 | N7 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1139 | 306 | M/U | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1140 | 336 | E6 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |

Work-list rows (`glossary_naming_decisions.md`, by line):

- line 1133: | 29 | (top) | E6 | ``` \code{dev/review\_2026-08-22/repros/S1b/})} ``` | ``` drop the dev-path citation (\code{dev/review\_2026-08-22/repros/S1b/}): shipped text cites no `dev/` paths ``` |
- line 1134: | 77 | § Setting | M/U | "of a zero-padded unfolding, and the row index of an unfolding is often" | "of a zero-padded matricization or unfolding, and its row index is often" |
- line 1135: | 90 | § The failure mode | M/U | "the rows of an unfolding are" | "the rows of a matricization or unfolding are" |
- line 1136: | 106 | § The failure mode | N7 | "padded restart" | "warm start (zero-padded)" |
- line 1137: | 113 | § Prior art | E6 | ``` \code{README}, under \code{repros/S1b/}). Nobody relies on the SVD's null-space completion to grow ``` | ``` drop "under \code{repros/S1b/}" (a dev path) ``` |
- line 1138: | 126 | § Prior art | N7 | "padded restart" | "warm start (zero-padded)" |
- line 1139: | 306 | § Integration into the T3 sweeps | M/U | "The row mask of a mid-sweep unfolding" | "The row mask of a mid-sweep matricization or unfolding" |
- line 1140: | 336 | § Alternatives: designed, measured, rejected | E6 | ``` \code{dev/review\_2026-08-22/repros/S1b/}.) ``` | ``` drop the dev-path citation (\code{dev/review\_2026-08-22/repros/S1b/}) ``` |

## `docs/padded_frame_cone.tex`

| list | line | item | status | note |
|---|---|---|---|---|
| 1146 | 96 | M/U | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1147 | 120 | N5 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing -- and this row sits inside a fenced equation line (K11/K12) |
| 1148 | 121 | N5 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing -- and this row sits inside a fenced equation line (K11/K12) |
| 1149 | 121 | N5 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1150 | 129 | N5 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing -- and this row sits inside a fenced equation line (K11/K12) |
| 1151 | 275 | N5 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1152 | 302 | N5 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1153 | 330 | N5 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing -- and this row sits inside a fenced equation line (K11/K12) |
| 1154 | 330 | N5 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing -- and this row sits inside a fenced equation line (K11/K12) |
| 1155 | 340 | M/U | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1156 | 341 | N5 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |
| 1157 | 358 | N5 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |

Work-list rows (`glossary_naming_decisions.md`, by line):

- line 1146: | 96 | § Frames of a T3, and augmented frames | M/U | "the tensor unfolded with $x$'s side as rows" | "the tensor reshaped with $x$'s side as rows (a matricization at a Tucker edge, an unfolding at a TT edge)" |
- line 1147: | 120 | § Frames of a T3, and augmented frames | N5 | "A-block" | "old block" |
- line 1148: | 121 | § Frames of a T3, and augmented frames | N5 | "A-block" | "old block" |
- line 1149: | 121 | § Frames of a T3, and augmented frames | N5 | "P-block" | "new block" |
- line 1150: | 129 | § Frames of a T3, and augmented frames | N5 | "A-block" | "old block" |
- line 1151: | 275 | § One step on cores | N5 | "A-block" | "old block" |
- line 1152: | 302 | § One step on cores | N5 | "A-block" | "old block" |
- line 1153: | 330 | § One step on cores | N5 | "A-block" | "old block" |
- line 1154: | 330 | § One step on cores | N5 | "P-block" | "new block" |
- line 1155: | 340 | § The start | M/U | "with the ragged unfolding's row length" | "with the row length of the ragged matricization or unfolding" |
- line 1156: | 341 | § The start | N5 | "A-block" | "old block" |
- line 1157: | 358 | § The start | N5 | "A-block" | "old block" |

## `docs/shared_t3_math.tex`

| list | line | item | status | note |
|---|---|---|---|---|
| 1163 | 615 | N7 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority); its PDF is committed, so a .tex-only edit would leave the two disagreeing |

Work-list rows (`glossary_naming_decisions.md`, by line):

- line 1163: | 615 | § Rank continuation: edge conditioning under sharing | N7 | "padded restarts" | "warm start (zero-padded)" |

## `docs/symmetric_probe_derivatives.tex`

| list | line | item | status | note |
|---|---|---|---|---|
| 1169 | 331 | N1 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority) |
| 1170 | 348 | N1 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority) |
| 1171 | 547 | N1 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority) -- and this row sits inside a fenced equation line (K11/K12) |
| 1172 | 634 | N1 | deferred | math-note row: the list schedules these for the note's next rebuild (lower priority) |

Work-list rows (`glossary_naming_decisions.md`, by line):

- line 1169: | 331 | § The unifying view and the implementation | N1 | "sample stack" | "probe stack" |
- line 1170: | 348 | § The unifying view and the implementation | N1 | "sample stack" | "probe stack" |
- line 1171: | 547 | § Extensions (implemented in the code) | N1 | "sample stack" | "probe stack" |
- line 1172: | 634 | § Recurrence and convolution realization | N1 | "sample stack" | "probe stack" |
