# Survey 08: the notation, the names and the types of the sampling variables

Surveyed 2026-12-05 by an agent (Claude Opus 5.5), read-only. Branch `graded-messages`, head `ae7db51d`.

Assigned documents (all under `/home/nick/repos/T3Toolbox/dev/graded_messages/`): `SAMPLE_VARIABLES.md` (469 lines),
`TYPE_CATALOG.md` (406), `NOTATION_HISTORY.md` (438), and the 13 files of `reviews/notation_2026-11-15/` (2,279 lines).
All were read in full. To answer the question "are the two references still true of the code?", the module
docstrings of `t3toolbox/backend/sampling_variables.py`, `sampling_definitions.py`, `sampling_steps.py`, `jets.py`
and `probing.py` (the transposes), and `docs/glossary.md` ("Symbols"), were read in part, and `grep` was run over
`t3toolbox/`. Nothing was run except one import that lists the slots of `HeldVariables` and the `__all__` of
`sampling_definitions`.

**Vocabulary used below** (the refactor's private words, defined once):

- *sampling variable*: an intermediate array of a sampling operation (`probe`, `apply`, `entries`): the contraction
  of the part of the Tucker-tensor-train network on one side of one edge.
- *frame* `(D, U, L, R)`: the four core stores of an orthogonal frame (down Tucker cores, up TT cores, left and right
  TT cores); *base point* `(D, L)`: the tensor itself; *corewise point* `(B, G)`: a T3's own cores, one basis per edge.
- *grade*: what was put into the subnetwork: nothing (plain), a direction (dot), the seed (tilde), both (tilde-dot).
- *seed* `w_tilde`: the weighted residual (or another element of the data predual) turned into a dual jet, put in
  place of an input by the transpose.
- *jet*: Taylor coefficients of a polynomial in the jet variables `s_1 .. s_m`, on the box `F = (n_1+1, .., n_m+1)`
  for the jet shape `order = (n_1, .., n_m)`; *dual jet*: a linear functional on jets, stored *turned* (every jet axis
  flipped); *corner coefficient*: the coefficient of `s_1^n_1 .. s_m^n_m`, the readout that pairs a dual jet with a jet.
- *the Claude doc*: a claude.ai document (artifact `PvTCvDZBKaPKqRTnntH42s`) whose tabs mirrored the folder's files
  until 2026-11-16; abandoned since 2026-11-19 (`README.md` lines 194-204: "far behind the files ... do not read it").
- *the supervisor*: the orchestrating Claude session; *editor* / *reviewer*: agents it ran.

## 1. Inventory

| Path (under `dev/graded_messages/`) | What it is | Dates | Status | Disposition |
| --- | --- | --- | --- | --- |
| `SAMPLE_VARIABLES.md` | Taxonomy, definitions (recurrence + subnetwork), shapes, types, old-to-new map of the 22 variables | 2026-11-15 to 11-19 | REFERENCE, partly stale (sections 5.3, 7, 10, 11; see section 7) | KEEP until P19 after named corrections, then FOLD into `docs/sampling_variables.md` |
| `TYPE_CATALOG.md` | Claude's analysis: jet vs dual jet, vector vs covector, Riesz maps, arrows on edges | 2026-11-15 to 11-16 | SUPERSEDED by the M-arc types (`P`, `P*`, `Y`, `Y*`, `X*`) in the code docstrings, glossary and `tests/_typing_laws.py`; sections 8 to 12 (arrows, Riesz maps) still the only record of their topic | FOLD sections 5, 8 to 12 (arrow convention, flip, Riesz maps) into the planned `docs/sampling_variables.tex`; ARCHIVE the rest |
| `NOTATION_HISTORY.md` | Deprecated names and naming ideas, moved verbatim; timeline; script renames | 2026-11-13 to 11-16 | RECORD | ARCHIVE (keep findable: it decodes every older note) |
| `reviews/notation_2026-11-15/SURVEY.md` | Survey of 103 places to change for the notation; questions Q1 to Q10 | 2026-11-15/16 | RECORD | ARCHIVE |
| `reviews/notation_2026-11-15/DIAGRAM_TEST.md` | Opus agent drew 21 diagrams from the page alone; 17 unclear points fixed | 2026-11-16 00:00-00:30 | RECORD | ARCHIVE |
| `reviews/notation_2026-11-15/EDIT_REPORT_r1.md` | Editor round 1: every survey finding handled; moves to `NOTATION_HISTORY.md` | 2026-11-16 (`78b4016`) | RECORD | ARCHIVE |
| `reviews/notation_2026-11-15/REVIEW_r1.md` | Reviewer round 1: NOT SATISFIED, 3 blocking, 16 non-blocking, `(D_dot, L_dot)` list | 2026-11-16 | RECORD | ARCHIVE |
| `reviews/notation_2026-11-15/EDIT_REPORT_r2.md` | Editor round 2: fixes, `(D_dot, L_dot)` carried through | 2026-11-16 (`f478555`) | RECORD | ARCHIVE |
| `reviews/notation_2026-11-15/REVIEW_r2.md` | Reviewer round 2: SATISFIED, three wording points | 2026-11-16 | RECORD | ARCHIVE |
| `reviews/notation_2026-11-15/DOC_EDIT_REPORT.md` | Phase B: Claude doc tabs brought in step (new Notation history tab) | 2026-11-16 (`f67b1dc`, `0d23d99`, `235a045`) | RECORD | ARCHIVE |
| `reviews/notation_2026-11-15/DOC_REVIEW_r1.md` | Review of phase B: SATISFIED; tab-vs-file differences outside notation | 2026-11-16 | RECORD | ARCHIVE |
| `reviews/notation_2026-11-15/DOC_SYNC_e278ea7.md` | "Target decisions" tab synced to file, rev 146 to 160/162 | 2026-11-16 ~04:20 | RECORD | ARCHIVE |
| `reviews/notation_2026-11-15/DOC_SYNC_229da9d.md` | Four tabs synced; `Jp_sumsq` to `Jp_norm_sq`; 8.1 notes | 2026-11-16 | RECORD | ARCHIVE |
| `reviews/notation_2026-11-15/DOC_SYNC_1065955.md` | "Target decisions" tab synced: 8.3 parts 1 to 3 | 2026-11-16 | RECORD | ARCHIVE |
| `reviews/notation_2026-11-15/DOC_SYNC_2fd9d05.md` | "Target decisions" tab synced: 8.4, the oracle note; drift found | 2026-11-16 | RECORD | ARCHIVE |
| `reviews/notation_2026-11-15/DOC_AUDIT_notes.md` | Audit of note placement in the "Target decisions" tab; tab-only notes listed | 2026-11-16 | RECORD | ARCHIVE |

The folder `reviews/notation_2026-11-15/` holds only these 13 Markdown files. The DOC_* files concern the Claude doc
(and through it `TARGET_DECISIONS.md`), not the notation; they matter only if the Claude doc is kept.

Scripts the assigned documents depend on (not assigned; listed for the reader): `scripts/review/sample_variables_check.py`
(the page's check), `type_catalog_check.py`, `arrow_type_check.py`, `gauge_arrow_check.py`, `tilde_multiplier_check.py`,
`subtree_gauge_check.py`, `jet_steps_check.py`, the record `scripts/review/expected_review_output_3dc15d9.txt`, and
`scripts/variable_diagrams_gen.py` (the 28 diagrams). `sample_variables_check.py` and `jet_steps_check.py` call library
functions that no longer exist (`probing.compute_deta_tilde` and its three siblings; `backend.fitting.ProbeDerivativesKind`;
grep: 0 hits in `t3toolbox/`), so they no longer run against the library as written (inferred from the source, not run).
Their role is taken by `tests/test_sampling_definitions.py`, `test_sampling_identities.py`, `test_type_laws.py`.

## 2. What was done

**Before the decision.**
- 2026-11-13/14, phase 1 (`PROPOSAL.md`, written against `89ac203f`): letters `w`, `z`, `xi`, `eta`, `mu`, `nu`, and
  `phi` for the value of apply and entries; grades by suffix `_t` (a core replaced by its variation), `_z` (a residual
  inserted), `_tz` (both). Blocks `dB_z`, `dG_z`, `dB_tz`, `dG_tz` (`NOTATION_HISTORY.md` section 1).
- 2026-11-14, review decision 8 (`REVIEW_DECISIONS.md` entry 8): grades `_dot`, `_tilde`, `_tilde_dot`; the right of a
  bond swept through `L` became `gamma` ("an auxiliary variable, not a `nu`"); the seven `*_term` functions and the
  per-site `*_step` functions. `_dot` meant the frame's dot, along `(V, H)`.
- 2026-11-15, 04:57: the maintainer asked for a catalog of types; `TYPE_CATALOG.md` sections 1 to 7 written, checked by
  `scripts/review/type_catalog_check.py` (30 arrays; arbitrary changes of basis, worst relative error 1e-15).
- 05:20 to 05:50: the arrow picture (section 8), arrows on the cores (section 9, `arrow_type_check.py`: 424
  contractions and 176 sums in 22 step functions type check at order 2, `d = 4`), the convention (section 10, target
  decision 9.5), gauge conditions as `M M^T = I` checked (`gauge_arrow_check.py`, 4e-16 to 9e-16).
- 15:49: the tilde jet as a Lagrange multiplier; arrows of the base point (section 11; `tilde_multiplier_check.py`,
  top-coefficient pairing right to 5e-15..1e-11, slot-by-slot pairing wrong by 0.2..30).
- 16:10: target decision 2.4 decided (section 12).
- 21:57: six variables without a name listed; 21:59 "consistency with T4S is not to be attempted".
- 22:11: `zeta` decided for the trunk through the base point's cores; options A and B for the raw dots set out.
- 22:24 to 22:41: naming from first principles (`TYPE_CATALOG.md` section 14, now `NOTATION_HISTORY.md` section 6;
  `subtree_gauge_check.py`): 4 sides x 2 bases x 4 grades = 32, of which 22 occur; two schemes; the second written out.
- 23:02: seven diagrams in the Claude doc (`scripts/variable_diagrams_gen.py`); 23:10 Greek letters, latex style.

**The decision and its propagation.**
- 2026-11-15, 23:23: target decision 9.6, "four letters and a basis" (commit `5d15a478`, with `SAMPLE_VARIABLES.md`
  and `sample_variables_check.py`). The maintainer set four steps (`REVIEW_DECISIONS.md` entry 57): (1) a page with
  the taxonomy and an old-to-new table; (2) an agent draws the remaining diagrams from the page alone; (3) an agent
  surveys the folder and the doc; (4) an editor and a reviewer iterate; old ideas kept, marked deprecated.
- 2026-11-16, 00:00-00:30, step 2 (`DIAGRAM_TEST.md`, commit `5a13d486`): an Opus agent drew 21 rows (15 variables,
  `z`, `Jp`, four blocks) from the page alone; all 21 right; 17 unclear places of the page fixed.
- 00:03 to 00:30: the maintainer's answers (`REVIEW_DECISIONS.md` entries 58, 59): tilde worry resolved (00:12); step
  functions by letter and grade (00:23); the corewise principle set aside (00:23); the raw core direction is
  `(D_dot, L_dot)` (00:30). Commits `474be90b`, `38a6bd8d`, `6700db59`.
- ~00:45, step 3: `SURVEY.md`, 103 findings over 10 files, the scripts, the figures and the doc; questions Q1-Q10.
- Step 4, round 1: editor (`EDIT_REPORT_r1.md`, commit `78b40161`, parent `38a6bd8`): `NOTATION_HISTORY.md` created
  (8 passages moved verbatim from `DESIGN_AFTER_REVIEW.md` 3.5 and 4.3, `TARGET_DECISIONS.md` notes to section 6,
  `TYPE_CATALOG.md` sections 13 and 14); seven live scripts renamed (only one function renamed:
  `gamma_tilde_dot_step` to `nu_tilde_dot_step`); the recorded output re-recorded, labels only (316 lines, no number
  changed). Reviewer (`REVIEW_r1.md`): NOT SATISFIED, B1 to B3 blocking.
- Step 4, round 2 (`EDIT_REPORT_r2.md`, commit `f4785558`, parent `edc584b`): B1-B3 and N1-N16 fixed, `B_dot`/`G_dot`
  replaced by `D_dot`/`L_dot` at the base point everywhere. `REVIEW_r2.md`: SATISFIED. Closed at `f67b1dc9`.
- 04:46: `Jp_sumsq` renamed `Jp_norm_sq` (`NOTATION_HISTORY.md` section 8).
- Phase B (Claude doc): `DOC_EDIT_REPORT.md` (new "Notation history" tab; Type catalog, Design after review, Target
  decisions rev 128 to 138, Evaluator, Tab 1, API impact, Worked example); `DOC_REVIEW_r1.md` SATISFIED; follow-ups at
  `0d23d99` (3.3, 3.7) and `235a045` (centers). Then four diff-based syncs of the "Target decisions" tab (`DOC_SYNC_*`,
  rev 146 to 176) and an audit of note placement (`DOC_AUDIT_notes.md`, rev 176 to 180).
- 01:36: 3.3 decided (tilde names mean the residual's adjoint); 01:54 the center cores `Vc`, `Hc` (commit `235a0458`).
- 2026-11-17: P2 built `t3toolbox/backend/sampling_definitions.py`, the dense reference module, one function per
  variable with the page's names (commit `a38d1a3a`); the P2 review added `SAMPLE_VARIABLES.md` section 8's per-kind note
  and section 9's corewise names table (confirmed by the maintainer 12:02).
- 2026-11-19: `SAMPLE_VARIABLES.md` amended for the generalized jets (banner; sections 4, 6, 7: one jet group `J`, `F`,
  no `pp`, corner coefficient; commit `96196427`). Its last change.

**After the last change to these files** (none of these amended them; dates and commits from `git log`):
- 2026-11-22, `ccf10b0a`: the maintainer's notation for jets and the metric (`TARGET_DECISIONS.md`): `P` for the jet
  group (was `J`, which collides with the Jacobian `J`, `Jp`, `JtJp`), `Q` for the dual-jet group, `M` the data metric
  (was `W`), `[G]` for structural presence. `64465d8b` (M0): `J` to `P` in the code; input jet sizes `F_in`.
- 2026-11-23: M2 `68c10621` (y, the weight and residuals have the type of `z`); M3 `4e918692` (block sums weighted;
  `r_block_sumsq` is now `<r, M r>` per block); M4 `2ac0013c` (the transposes' data argument is `c`, an element of
  `Y`, replacing `ztildes`); M5 `fa72e22a` (algebraic types in signature comments).
- 2026-11-25, K0 `282b46a9`: the old sampling kernels deleted (every "library today" name of `SAMPLE_VARIABLES.md`
  section 10: `mus`, `tau_tildes`, `sigmas`, `dxis`, `etas`, ... now has 0 hits in `t3toolbox/`).
- 2026-12-01, K1 `6229d101`: the two weights `block_weight` and `full_weight`. 2026-12-02, K3 `13439805`: the ragged
  layer takes sequences only (an entries `index` is `d` arrays of shape `W`).

## 3. The design as it stands

### 3.1 The naming rule (target decision 9.6, locked 2026-11-15 23:23; in force in the code)

A sampling variable is the contraction of the subnetwork on one side of a cut edge. Three things identify it
(`SAMPLE_VARIABLES.md` section 2):

1. **The side contracted, by its letter.** `mu`: the left of bond `i` (sites `0 .. i-1`), travels left-to-right.
   `nu`: the right of bond `i` (sites `i .. d-1`), right-to-left. `xi`: the leaf below Tucker edge `i` (Tucker core `i`
   on its input), bottom-to-top. `eta`: the trunk above Tucker edge `i` (everything but that leaf), top-to-bottom.
2. **The basis of the cut edge, written only when it is not the letter's usual one.** The usual basis is the store
   the letter travels away from: `L` for `mu`, `R` for `nu`, `D` for `xi`, `U` for `eta`. So the other four are
   `mu_R`, `nu_L`, `xi_U`, `eta_D`. A bond has the bases `L` (size `rL_i`) and `R` (`rR_i`); a Tucker edge `D` (`nD_i`)
   and `U` (`nU_i`). `L` and `D` are the base point's own.
3. **The grade, suffixed: `_tilde` before `_dot`.** Name grammar: `<letter>[_<basis>][_tilde][_dot]`, index in
   brackets (`nu_L_tilde_dot[3]`). `mu[i]`, `nu[i]` sit on bond `i = 0 .. d`; `xi[i]`, `eta[i]` on Tucker edge
   `i = 0 .. d-1`. A mode edge (Tucker core to input) has one basis: `w`, `w_tilde`, `z`, `Jp` carry none.

- **In formulas and drawings**: the Greek letter, the tilde next to the letter, the dot above the tilde, the basis
  and the index as subscripts (`nu_L_dot[3]` is nu, dot above, subscript `L,3`). Code and plain text keep the
  underscore spelling. (The index after the basis is Claude's choice, not confirmed: section 5.)
- **Step functions are named by letter and grade only and serve both bases**; the basis of the result follows from
  the cores passed (`nu_step` with `R` cores makes `nu`, with `L` cores `nu_L`). The maintainer, 2026-11-16 00:23:
  "There is no need for extra step functions if they literally do the exact same things with different arguments."
  In force: `t3toolbox/backend/sampling_steps.py` docstring.
- **On a corewise point** `(B, G)` (one basis per edge) the names have no basis: `nu` there is the manifold call's
  `nu_L`, `eta` is `eta_D`, and likewise `nu_tilde`, `eta_tilde`, `nu_dot`, `eta_dot`, `nu_tilde_dot`,
  `eta_tilde_dot`. `mu_R_dot` and `xi_U_dot` do not exist there. A spelling with a basis is unknown on a corewise call
  (O-13). A corewise call passes `(B, G)` where a frame `(D, U, L, R)` would go; the engine derives the corewise
  graph from the manifold one, so each sweep runs once (`SAMPLE_VARIABLES.md` section 9; `sampling_variables.py`
  docstring, table "On a manifold frame | On a corewise point").
- **Private nodes of the engine** (code only, not on the page; a leading underscore means it cannot be wanted or held):
  `_frame.nu_L_dot`, `_frame.eta_D_dot` (frame's form) and `_raw.nu_L_dot`, `_raw.eta_D_dot` (raw form), behind the public
  route names `nu_L_dot`, `eta_D_dot` (the raw form wins when `core_directions` is given; O-12); the short forms
  `_eta_tilde_top`, `_eta_D_tilde_top`, `_eta_D_tilde_dot_top` (only the slots a block readout needs); and the
  twin path `_Jp.*` of the adjoint seeded by `Jp`. (The scripts' spelling `raw_nu_L_dot` was a script-local spelling,
  "not notation": `NOTATION_HISTORY.md` section 7.)

**What the rule replaced** (`SAMPLE_VARIABLES.md` section 10, "Four things to watch"): `mu_dot`, `xi_dot` changed
meaning (were the frame's dots, now the base point's raw dots; the frame's are `mu_R_dot`, `xi_U_dot`); the frame's
`nu_dot` and `gamma_dot` both became `nu_L_dot`, the frame's `eta_dot` and `zeta_dot` both `eta_D_dot` (the same arrays
along the undamped lift); `gamma` (= `nu_L`) and `zeta` (= `eta_D`) are retired letters. Beware: `gamma` now names the
data metric's scale (`M = gamma * block_weight**2 * full_weight**2`, `backend/jets.py` lines 29-55).

### 3.2 The stores, the directions, the network

- Frame stores at site `i`: `D[i]` `(nD_i, N_i)`, `L[i]` `(rL_i, nD_i, rL_(i+1))`, `R[i]` `(rR_i, nD_i, rR_(i+1))`,
  `U[i]` `(rL_i, nU_i, rR_(i+1))`. Bond `i` is left of site `i`; bonds `0` and `d` are closed by vectors of ones.
- The direction in the frame's form: `variations = (V, H)`, `V[i]` `(nU_i, N_i)` under `U[i]` in place of `D[i]`,
  `H[i]` `(rL_i, nD_i, rR_(i+1))` over `D[i]`, `L` cores left, `R` cores right.
- The direction in the raw form: `core_directions = (D_dot, L_dot)` at the base point (shapes of `D`, `L`). Named
  `(D_dot, L_dot)` by the maintainer 2026-11-16 00:30; the keyword is the library's `core_directions` (PART1_PLAN N2).
  On the corewise point the same is `(B_dot, G_dot)` in the documents; the engine takes it as `core_directions`.
- The center cores `(Vc, Hc)` (01:54): the base point written into the frame's hole; optional; the engine takes `Vc`
  only (the value `z[i] = z_term(eta[i], Vc[i])` without a sweep through `(D, L)`).
- The seven terms (contractions written in the notes; in the library they are names in docstrings, every term being
  one `contractions.jet_contract(...)` call in a step function): `xi_term` `'io,Wo->Wi'`, `mu_term` `'Wa,aib,Wi->Wb'`,
  `nu_term` `'aib,Wi,Wb->Wa'`, `eta_term` `'Wa,aib,Wb->Wi'`, `z_term` `'Wi,io->Wo'`, `V_term` `'Wi,Wo->io'`, `H_term`
  `'Wa,Wi,Wb->aib'`; with jets, the truncated product on the box `F`.

### 3.3 The glossary of sampling variables (for the consolidated documents)

Shapes on the ragged layout, in the code's current notation (`sampling_variables.py` docstring table): `P` the jet
axes (sizes `F`, or `min(F_in_i, F)` for the leaves), `W` the samples, `K` the directions (present on everything
linear in the direction), `C` the base points; the uniform layout adds a leading `(d,)` or `(d+1,)`. Type: the code's
algebraic type (`P` a jet on an edge; `P* turned` a dual jet stored turned; `Y*` the measurements; `Y turned` an element
of the predual, turned; `X*` a block of the parameters' dual). The "old names" column is the history.

| Name | Definition (one line) | Shape at index `i` | Type | Old names |
| --- | --- | --- | --- | --- |
| `w[i]` | the input jet of mode `i` (entries: an integer `index`, the unit vectors) | `F_in_i + W + (N_i,)` | `P_in_i⊗V_i` | `w` |
| `xi[i]` | `D[i]` applied to `w[i]` | `P + W + C + (nD_i,)`, sizes `min(F_in_i,F)` | `P` | `xis` (lib) |
| `mu[i]` | left of bond `i`: `L` cores of sites `0..i-1` over their `D` and inputs; `mu[0] = 1` | `P + W + C + (rL_i,)` | `P` | `mus` |
| `nu[i]` | right of bond `i`: `R` cores of sites `i..d-1` over `D` and inputs; `nu[d] = 1` | `P + W + C + (rR_i,)` | `P` | `nus` |
| `nu_L[i]` | the same through `L` cores | `P + W + C + (rL_i,)` | `P` | `gamma`; lib `nus` re-swept, `nu_c` |
| `eta[i]` | trunk above Tucker edge `i`: `eta_term(mu[i], U[i], nu[i+1])` | `P + W + C + (nU_i,)` | `P` | `etas` |
| `eta_D[i]` | trunk, every TT core an `L` core: `eta_term(mu[i], L[i], nu_L[i+1])` | `P + W + C + (nD_i,)` | `P` | `zeta`; unnamed |
| `xi_U_dot[i]` | `V[i]` applied to `w[i]` | `P + W + K + C + (nU_i,)`, leaf sizes | `P` | frame's `xi_dot`; `xi_t`; lib `dxis` |
| `mu_R_dot[i]` | left of bond `i`, `R` basis, direction `(V, H)` at one site `0..i-1` | `P + W + K + C + (rR_i,)` | `P` | frame's `mu_dot`; `mu_t`; lib `sigmas` |
| `xi_dot[i]` | `D_dot[i]` applied to `w[i]` | `P + W + K + C + (nD_i,)`, leaf sizes | `P` | `c_xi_dot`; lib `xis_dot` |
| `mu_dot[i]` | left of bond `i`, `L` basis, raw direction at one site `0..i-1` | `P + W + K + C + (rL_i,)` | `P` | `c_mu_dot`; lib `mus_dot` |
| `nu_L_dot[i]` | right of bond `i`, `L` basis, direction at one site `i..d-1` (raw or frame form: one array along the undamped lift) | `P + W + K + C + (rL_i,)` | `P` | `gamma_dot`, frame's `nu_dot`; lib `taus`, `nus_dot` |
| `eta_D_dot[i]` | trunk, `D` basis, direction at one site (at site `i` only `H[i]` or `L_dot[i]`) | `P + W + K + C + (nD_i,)` | `P` | `zeta_dot`, frame's `eta_dot`; lib `detas`, `etas_dot` |
| `w_tilde[i]` | the seed: `turn(b**2 f**2 r)` per slot (`b` block, `f` full weight), or a seed given | `F + W + C + (N_i,)` | `Y` turned | `w_z`; lib `ztildes` |
| `xi_tilde[i]` | `D[i]` applied to `w_tilde[i]` | `P + W + C + (nD_i,)` | `P*` turned | `xi_z`; lib `deta_tildes` |
| `mu_tilde[i]` | `mu[i]` with the seed in place of one of inputs `0..i-1`, summed (one array for all modes) | `P + W + C + (rL_i,)` | `P*` turned | `mu_z`; lib `tau_tildes` |
| `nu_tilde[i]` | `nu[i]` with the seed in place of one of inputs `i..d-1`, summed | `P + W + C + (rR_i,)` | `P*` turned | `nu_z`; lib `sigma_tildes` |
| `nu_L_tilde[i]` | `nu_L[i]` likewise | `P + W + C + (rL_i,)` | `P*` turned | `gamma_tilde` |
| `eta_tilde[i]` | `eta[i]` with the seed in place of one input other than `i` | `P + W + C + (nU_i,)` | `P*` turned | `eta_z`; lib `dxi_tildes` |
| `eta_D_tilde[i]` | `eta_D[i]` likewise; read only by the corewise gradient | `P + W + C + (nD_i,)` | `P*` turned | `zeta_tilde` |
| `xi_tilde_dot[i]` | `D_dot[i]` applied to the seed | `P + W + K + C + (nD_i,)` | `P*` turned | `xi_tz` |
| `mu_tilde_dot[i]` | left of bond, raw direction at one site and seed at one input (six terms) | `P + W + K + C + (rL_i,)` | `P*` turned | `mu_tz`; lib `tau_tildes_dot` |
| `nu_L_tilde_dot[i]` | right of bond, likewise | `P + W + K + C + (rL_i,)` | `P*` turned | `gamma_tilde_dot`; `nu_tz` |
| `eta_D_tilde_dot[i]` | trunk, likewise, seed not at input `i` | `P + W + K + C + (nD_i,)` | `P*` turned | `zeta_tilde_dot`; prototype `eta_tilde_dot` |
| `z[i]` | the value, mode edge `i` open: `z_term(eta_D[i], D[i])` or `z_term(eta[i], Vc[i])` (apply: one array `F+W+C`; entries `W+C`) | `F + W + C + (N_i,)` | `Y*` | `z`, `phi` |
| `r` | `z - y` | as `z` | `Y*` | |
| `f` | the misfit `1/2 <r, M r>` (`b**2 f**2` weights) | `C` | real | |
| `r_block_sumsq` | `<r, M r>` per block (mode and slot), weighted as `f` since M3 | `(d,) + F` (apply `F`) | real | was unweighted until M3 |
| `Jp[i]` | the direction's output: `z_term(eta_D_dot[i], D[i]) + z_term(eta[i], V[i])` (also a raw route) | `F + W + K + C + (N_i,)` | `Y*` | `z_t`, `phi_t` |
| `Jp_norm_sq` | `<Jp, M Jp>` | `K + C` | real | `Jp_sumsq` (until 2026-11-16 04:46) |
| `V_tilde[i]` | corner coefficient of `V_term(eta_tilde[i], w[i]) + V_term(eta[i], w_tilde[i])`, summed over samples | `C + (nU_i, N_i)` | `X*` | `dB_z` |
| `H_tilde[i]` | corner coefficient of the three `H_term`s of `mu`, `xi`, `nu` with the tilde on one | `C + (rL_i, nD_i, rR_(i+1))` | `X*` | `dG_z` |
| `g` | `(V_tilde, H_tilde)`, seed from the weighted residual | pair | `X*` | |
| `JtJp` | the same blocks, seed from the weighted `Jp` (private `_Jp.*` path), or `J^T` of a held `Jp` | `K + C + ...` | `X*` | |
| `V_tilde_dot[i]` | `D[i]` taken out, raw direction at one site, seed at one input | `K + C + (nD_i, N_i)` | `X*` | `dB_tz` |
| `H_tilde_dot[i]` | `L[i]` taken out, likewise (nine `H_term`s) | `K + C + (rL_i, nD_i, rL_(i+1))` | `X*` | `dG_tz` |
| `Kp` | `(V_tilde_dot, H_tilde_dot)`, the curvature product at the base point | pair | `X*` | |

With `sum_over_samples=False` a block keeps `W` (`W + [K] + C` and the core's shape). For apply and entries `xi_tilde`,
`mu_tilde`, `xi_tilde_dot`, `mu_tilde_dot` are zero in truth and are not names of the engine's graphs (asking raises);
the seed sits on the vector of ones that closes bond `d`. Entries has no jets.

### 3.4 Relations between variables

- **Twenty-two of thirty-two** (`SAMPLE_VARIABLES.md` section 3): the base point's bases (`L`, `D`) carry all four sides
  in all four grades (16); the frame's other bases (`R`, `U`) add `nu`, `nu_tilde`, `eta`, `eta_tilde`, `mu_R_dot`,
  `xi_U_dot` (6). `mu_R` and `xi_U` occur only with a dot.
- **One dot** (section 5.2): along the undamped lift of `(V, H)`, the frame's dots and the raw dots are one tangent
  vector: `nu_L_dot`, `eta_D_dot` are the same arrays in both forms; `mu_dot`/`mu_R_dot` and `xi_dot`/`xi_U_dot` are one
  side in two bases. Limits: with slack ranks `mu_R_dot` is the image of `mu_dot` but not conversely; with curvature
  damping the lifted direction is not exactly the tangent (not examined).
- **Multiplier pairings** (section 8; `sampling_definitions.py` docstring): a tilde variable is the multiplier of the
  dot of the other side of the same edge, in the same basis: `nu_tilde` of `mu_R_dot`, `eta_tilde` of `xi_U_dot` (every
  kind); `mu_tilde` of `nu_L_dot`, `xi_tilde` of `eta_D_dot` (probe only).
- **The tilde names mean the residual's application** (3.3, 2026-11-16 01:36): in a call computing `JtJp` and `Kp`
  together, the public tilde names are those seeded by the residual; the `Jp`-seeded ones are private.
- **What each output reads** (section 6): `z` reads `xi, mu, nu_L, eta_D`, or with `Vc` `xi, mu, nu, eta`; `g`,
  `JtJp` read the plain and tilde of the frame's bases; `Jp` the plain and the frame's dots; `Kp` the base point's
  family in all four grades.

### 3.5 Types

**In the code (the M arc, 2026-11-22/23; the current statement).** Jets on the box `F` form the ring `P`; its dual
`P*`, stored turned. Measurements `Y*` (probe `P⊗V_i*` per mode, apply `P`, entries real): `z`, `y`, `r`, `Jp`. The
predual `Y`: where the data metric `M: Y* -> Y` lands and the transposes start (`J^T: Y -> X*`). `M = gamma *
block_weight**2 * full_weight**2`; the seed is `M` at `gamma = 1`, then the turn (`backend/jets.py` lines 26-55). The
transposes take `c`, an element of `Y`, paired slot by slot with `z`, and apply no metric (`backend/probing.py`
lines 128-176). Under `s_j -> l_j s_j` a `P` slot `k` scales as `l^k`, a turned slot as `l^-(n-k)`, a block not at
all (`sampling_variables.py` docstring; tested in `tests/test_type_laws.py`). Letters (glossary "Symbols"): `P` jets,
`Q` dual jets (reserved), `F` the box, `J` the Jacobian only, `M` the data metric.

**In `TYPE_CATALOG.md` only (dev; not in code or docs).** The network factor of each variable: spaces `N` (mode),
`XD`, `XU` (Tucker edge, two bases), `AL`, `AR` (bond, two bases). Rules: the letter gives the variance (`mu`, `xi`,
`w` vectors; `nu`, `eta`, `z`, `Jp` covectors); the basis gives the space; the grade gives the order factor (plain,
dot: jets; tilde, tilde-dot: dual jets). The tilde changes only the order factor; that leftover dual is the reversal
(section 2). Inside the sampling layer no inner product of a network space is used (section 4); the one Riesz map is the
data metric at the seed (section 5); "the flip" (dual jet to representing jet) is not a Riesz map (pseudo-inner
product, not positive). Two maps are not Riesz maps: the flip, and Taylor-to-derivative coordinates (jets times `t!`,
dual jets times `1/t!`).

**The arrows (target decision 9.5; dev only, planned for the P19 note).** Every edge carries one arrow; a leg is `+`
where the arrow enters a core, `-` where it leaves; a contraction is well typed when it joins the two ends of one
arrow. Convention: an arrow pointing into a core marks a dual index, out of a core a plain index (the arrow shows the
way a vector travels). Frame arrows point away from each store towards the hole: `D` bottom-to-top, `L` left-to-right,
`R` right-to-left, `U`'s leg `i` top-to-bottom; `V`, `H` holes take every arrow in. The arrows are the gauge conditions
(each frame core satisfies `M M^T = I` as a map along its arrows; the last `L` and first `R` cores carry the norm and
are the known exception). A variable flows against the arrows exactly when its name carries a basis, and the outputs
`z`, `Jp` do; everything else flows with them (`TYPE_CATALOG.md` section 9; `SAMPLE_VARIABLES.md` section 7). Words:
"left-to-right", "right-to-left", "bottom-to-top", "top-to-bottom"; "left", "right", "up", "down" alone stay with the
stores (positions).

## 4. Decisions

| Source | Decision | Who | How firm | Purpose and limit | In force? |
| --- | --- | --- | --- | --- | --- |
| `NOTATION_HISTORY.md` s.1; `REVIEW_DECISIONS.md` 8 (2026-11-14) | Grades `_dot`/`_tilde`/`_tilde_dot`; `gamma` for `nu` through `L`; seven `*_term`, per-site `*_step` | unclear (review decision 8; another survey covers the log) | not recorded | | Grades and terms yes; `gamma` no |
| `TYPE_CATALOG.md` s.10 (2026-11-15 05:39) | The typing rule is "the two ends of one arrow"; flowing with or against is a separate property | Nick, agreeing to a recommendation: "I agree with the first rule change, this is right." | not recorded | | Yes (dev only) |
| `TYPE_CATALOG.md` s.10 (05:39-05:47), target 9.5 | Inward arrow = dual index, outward = plain | Nick, his own words (lean); "All good except the name suggestion." (05:47) | firm (decided, 9.5) | State the convention once wherever arrows are used (TeNPy labels the other way) | Yes; not yet in docs (P19 note) |
| `TYPE_CATALOG.md` s.10 (05:47) | Claude's suggestion (direction words only for names, arrows relative to the hole) rejected; arrows described by their diagram direction | Nick, his own words: "Describing directionality with respect to diagrams ... is immensely valuable to humans ... It's a risk that is worth it" | firm | Risk accepted: store names say position, arrows say the other way | Yes |
| `TYPE_CATALOG.md` s.10 (05:49-05:50) | Arrow words "left-to-right", "right-to-left", "bottom-to-top", "top-to-bottom" | Nick, his own words | not recorded | | Yes |
| `TYPE_CATALOG.md` s.10 | Weighted inner products for orthogonality of weighted networks: parked | Nick, his own words: "this is a task for another arc" | parked | Orthogonalization out of the refactor's scope (scope guidance 1.1) | Parked |
| `TYPE_CATALOG.md` s.11 (15:49) | Base point arrows: a gauge convention, bottom-to-top and left-to-right; last `L`, first `R` inward like `H` | Nick, his own words ("I think the gauge can be ..."); Claude agreed | tentative | | Not recorded as decided. **REVISIT**: needed if P19 draws arrows on base-point cores |
| `TYPE_CATALOG.md` s.12 (16:10), target 2.4 | Tilde variables stored turned; misfit's inner product slot by slot (no reversal); `r = S(x) - data`; two seams (fitting: data and weight; frontend transposes: a residual of the type of `z`, dualized inside); `w_tilde` names the seed | Nick's statement plus three precisions he agreed to | firm (decided) | | Partly. **REVISIT**: the frontend-transpose seam was changed by M4 (argument `c` in `Y`, no metric applied); not reconciled in this file |
| `NOTATION_HISTORY.md` s.4 (22:11) | `zeta` for the trunk through the base point's cores | Nick, his own words: "zeta is great!" | firm at the time | | No: superseded 72 minutes later (9.6) |
| `TARGET_DECISIONS.md` note "Names and the T4S paper" (21:59) | No attempt to keep T4S's notation | Nick, his own words: "Trying to keep consistency with the t4s paper's notation through this refactor is an impossible task." | firm | A paper-to-code map instead (P19) | Yes |
| `TARGET_DECISIONS.md` 6.4 / `REVIEW_DECISIONS.md` 53 (21:57) | Every variable can be wanted and held, and is named | Nick (confirmed) | firm | | Yes (`HeldVariables` has a slot per public variable) |
| `SAMPLE_VARIABLES.md` status; target 9.6 (23:23) | Four letters and a basis, then the grade | Nick, his own words: "This is excellent and further confirms that this notation is the right one. I want to lock in this new notation." | firm | Readable without a table; one spelling per array on a corewise call | Yes; the code uses it throughout |
| `TARGET_DECISIONS.md` 3.1 note | 3.1 ("letters and grades the right primitives?") closed by 9.6 | orchestrator (Claude): "Claude's reading of his decision, to be corrected if wrong" | not recorded | | **REVISIT** (d): an inference on the maintainer's call, never confirmed; low stakes |
| `REVIEW_DECISIONS.md` 56 (23:10); page s.2 | Greek letters with tilde/dot above, basis as subscript, in drawings and formulas | Nick, his own words ("one modification I would suggest ...") | not recorded | Code keeps underscores | Yes |
| `REVIEW_DECISIONS.md` 56; page s.11 | The site index as a subscript after the basis (`L,3`) | orchestrator (Claude's choice, "to be corrected if wrong") | tentative | | **REVISIT** (d): still listed open in page s.11 |
| `REVIEW_DECISIONS.md` 59 (00:23); page s.5 | Step functions by letter and grade, serving both bases | Nick, his own words (quoted in 3.1 above) | firm | Replaces his 00:03 answer "I would prefer to have separate step functions" | Yes (`sampling_steps.py`) |
| `REVIEW_DECISIONS.md` 58-59 (00:03, 00:23); page s.11 | The corewise principle ("the engine remains manifold-focused; the caller puts in B and G") set aside | Nick, his own words: "The against is more convincing, particularly the extra sweep cost. This will be a real performance hit and is unacceptable." | firm | A corewise call must not sweep twice | Yes |
| page s.9 (2026-11-16 16:55) | A corewise call passes `(B, G)` in place of a frame; the structure of the argument says which call it is | unclear (the page says "decided"; not in my documents who) | not recorded | Visible under `jit` | Yes (code) |
| page s.9; PART1_PLAN O-13 | A corewise call does not accept spellings with a basis | unclear (the plan's O-13) | not recorded | | Yes (code); page s.11 still says open (stale) |
| page s.9 (2026-11-17 12:02) | The corewise names table | Nick, agreeing to a recommendation: "those are fine" | not recorded | | Yes (code table identical) |
| `REVIEW_DECISIONS.md` 59 (00:30) | The raw core direction is `(D_dot, L_dot)`; `(B_dot, G_dot)` on the corewise point | Nick, agreeing to a recommendation: "Ok with D_dot and L_dot." | not recorded | The keyword (`core_direction` suggested, "not spoken of") settled as `core_directions` in PART1_PLAN N2 | Yes |
| page s.5.3 (01:36), target 3.3 | The tilde names always mean the residual's application | unclear in my documents (another survey covers `TARGET_DECISIONS.md`) | firm (decided) | | Yes (`_Jp.*` private) |
| page s.1, s.11 (01:54) | Center cores named `Vc`, `Hc`; optional; inconsistent with `(D, L)` is an error in safe mode | unclear | not recorded | | Names yes; the engine checks nothing numerical (section 7) |
| `NOTATION_HISTORY.md` s.8 (04:41-04:46) | `Jp_sumsq` renamed `Jp_norm_sq`; `r_block_sumsq` keeps its name | Nick, his own words: "Go with Jp_norm_sq." | firm | "the desired quantity is `||Jp||=<Jp,Jp>` under weighted norm" | Yes; but `r_block_sumsq` became weighted at M3, so the stated reason for keeping its name (unweighted) no longer holds. **REVISIT** (c) |
| `REVIEW_DECISIONS.md` 57 (23:23) | The four steps of the propagation; old ideas kept, marked deprecated, moved to the bottom or an archive | Nick, his own words | firm | | Done |
| `SURVEY.md` s.7 Q1-Q10; `EDIT_REPORT_r1.md` | Supervisor's rulings: rename live scripts (Q3), re-record output in place (Q4), move `TYPE_CATALOG.md` 13-14 (Q5), treat `DESIGN_AFTER_REVIEW.md` as live (Q6), "mode edge" notice only (Q8), row 3.2 gloss only (Q10), `raw_` script prefix (Q2) | orchestrator (Claude) | not recorded | Editorial | Done; routine |
| `DIAGRAM_TEST.md` | The diagram agent's devices accepted: a dot over a store for the raw direction, a dashed box for a core taken out, a dashed circle for an input's place | orchestrator (Claude) | not recorded | | In the Claude doc only |
| `TARGET_DECISIONS.md` (2026-11-22, `ccf10b0a`) | `P` jet group (was `J`), `Q` dual-jet group, `M` data metric, `[G]` presence | Nick (recorded as "the maintainer"; not in my set) | firm | `J` kept for the Jacobian | Yes; supersedes page s.7's `J` |

## 5. Open items

1. **`SAMPLE_VARIABLES.md` corrections owed since 2026-11-19** (the full list is in section 7 below): `J` to `P` and
   `J_in_i` to `F_in_i` (s.7, banner); the seed is `turn(block_weight**2 * full_weight**2 * r)`, not "the weighted
   residual" with an unnamed weight; the library's `ztildes` is now `c` (an element of `Y`) and the transposes apply no
   metric (s.5.3); the "In the library today" column of s.10 names kernels deleted at K0, so it is now "in 2026.5.0";
   s.5.3's "the library's `deta_tilde` ... `_tau_tilde_step`" likewise; the public `w_tilde` has no `K` (s.7); the
   entries `index` is `d` arrays of shape `W` on ragged (s.7); s.11's "which spellings a corewise call accepts is still
   open" is settled (O-13); the "Checked by" line names a script that no longer runs against the library. Scheduled:
   P19 (the page grows into `docs/sampling_variables.md` and the release notes take the s.10 map, `PART1_PLAN.md`
   section 8), or earlier if the file stays the reference until then.
2. **Kp's dots with curvature damping above zero.** With damping the lifted direction is not exactly the tangent, so
   the dots `Kp` reads are along a slightly different direction. "Not examined" (`SAMPLE_VARIABLES.md` s.5.2 and s.11;
   `NOTATION_HISTORY.md` s.6 "Two limits"). Unscheduled.
3. **Where the index goes in a formula** (`nu` with subscript `L,3`): Claude's choice, never confirmed by the
   maintainer (`SAMPLE_VARIABLES.md` s.11 last bullet; `REVIEW_DECISIONS.md` 56). Needed for P19's diagrams and note.
4. **The base point's arrows** (bottom-to-top, left-to-right; the last `L` and first `R` cores as exceptions): the
   maintainer's "I think", with Claude's agreement, not recorded as decided (`TYPE_CATALOG.md` s.11). Needed if the
   P19 note (`docs/sampling_variables.tex`, "the arrows", `PART1_PLAN.md` section 8 layer 4) draws arrows. P19.
5. **The arrow convention must be stated once wherever arrows are used** (TensorKit.jl reads arrows one way, TeNPy
   the other: `TYPE_CATALOG.md` s.10), and the naming hazard noted: store names say position, arrows point the other
   way (s.9, last paragraph; the 2026.5.0 store rename swapped up/down from direction to position). P19 caveat.
6. **Not checked: a padded uniform frame as a further exception to `M M^T = I`** (`M M^T` a projector)
   (`TYPE_CATALOG.md` s.11, last bullet). Unscheduled.
7. **Weighted inner products for the orthogonality of weighted networks** (forms on internal edges): parked by the
   maintainer for another arc (`TYPE_CATALOG.md` s.10). Unscheduled (outside the refactor).
8. **Old-to-new name map for the release notes** (`PART1_PLAN.md` section 8 "Records" cites `SAMPLE_VARIABLES.md`
   s.10): its "library" column is the map from 2026.5.0 kernel names (`mus`, `sigmas`, `tau_tildes`, `dxis`, ...). P19.
9. **The 28 variable diagrams exist only in the abandoned Claude doc** and in `scripts/variable_diagrams_gen.py`
   ("no file of its own": `README.md` line 196). P19's page wants a diagram per variable (`PART1_PLAN.md` section 8
   layer 2) and plans different, graph-generated dependency diagrams; whether to reuse the generator is undecided. One
   caption was wrong in the tab ("with a direction" for `mu_R_dot`, `DOC_REVIEW_r1.md` DN1). P19.
10. **The Claude doc's fate.** Abandoned since 2026-11-19 ("far behind ... do not read it for the state"). Never
    reconciled: six tab-only notes in "Target decisions" ("2.4, since the catalog" and "2.9, three forms compared",
    both stale duplicates; "T3Toolbox 2026.5.0 (17:10)"; "4.5."; "6.2, where each form is used."; "Approved at 04:26");
    section 5 nesting; "Assessment of 2.7" shape; older wording in section 2 notes; the section 6 note "The seeds
    (3.3)" still says "which seeded copies are public" (`DOC_AUDIT_notes.md`; `DOC_EDIT_REPORT.md` "Follow-up";
    `DOC_REVIEW_r1.md` "For the supervisor"). The audit's remedy, "rebuild the tab from the file", was never done.
    Needs the maintainer's call: retire the doc, or rebuild it. Unscheduled.
11. **Notation checker scripts no longer run against the library** (`sample_variables_check.py` Part D calls
    `probing.compute_deta_tilde` etc.; `jet_steps_check.py` uses `bfit.ProbeDerivativesKind`; both gone). Decide:
    freeze as records. Unscheduled (the consolidation).
12. **Docs still use pre-M names**: `ztildes` in `docs/transposes.md` lines 209-213 and
    `docs/batching_and_stacking.md` line 482; and `PART1_PLAN.md` section 8 still plans "the jet group `J`" for
    `docs/batching_and_stacking.md` and `docs/grouped_contractions.md`, which must be `P` (M0). P19 caveat.
13. **Caveat for tests and docs of the identities**: for apply and entries the multiplier rows of `mu_tilde` and
    `xi_tilde` do not hold (those variables are zero); "a test of the identities must not assume the first and third
    rows for apply and entries" (`SAMPLE_VARIABLES.md` s.8). Respected in `sampling_definitions.py`; carry into P19.
14. **"Mode edge" means two edges in the older notes**: in `PROPOSAL.md`, `WORKED_EXAMPLE.md`, `EVALUATOR.md` ("mode
    leg") it is the Tucker edge; on the page it is the edge from a Tucker core to its input (old "ambient edge")
    (`SURVEY.md` 1.2 item 9; Q8 ruled "notice only"). Caveat for whoever consolidates.
15. **Center-core consistency.** The page says centers that disagree with `(D, L)` are an error in safe mode
    (s.1). The engine "checks ... nothing numerical: four inconsistent stores give a wrong answer, with no error"
    (`sampling_variables.py` lines 2068-2085); the frontend checks frame consistency in safe mode (`t3toolbox/fitting.py`
    lines 1155-1175). Whether a check of `Vc` against `(D, L)` is owed anywhere: unknown. Possibly after Part 1 (the
    backend checkers, `PART1_PLAN.md` section 8 "safe-mode paragraph").
16. **`TARGET_DECISIONS.md` row 3.3 versus page s.5.3** (two descriptions of one row, `REVIEW_r1.md` O2): resolved by
    3.3 decided at 01:36 for the page; the Claude doc's section 6 note was left stale (item 10). Listed in case another
    survey finds the file's own section 6 note stale too.

## 6. Story material

- **How many notations.** About six schemes in ten days, four of them in ninety minutes. (1) Phase 1 (11-13/14):
  grade suffixes `_t`, `_z`, `_tz`. (2) Review decision 8 (11-14): `_dot`, `_tilde`, and a new letter `gamma`. (3) 22:11
  on 11-15: `zeta` beside `gamma`, with option A (mark the raw direction) or B (`sigma`/`tau` letters for the frame's
  tangent variables) for the colliding dots. (4) 22:24: the maintainer's own idea, name a variable by the core and leg
  it comes out of ("mu would become L2"). (5) "Eight letters", a letter per side per basis. (6) "Four letters and a
  basis", chosen at 23:23. A seventh change came a week later: the jet group `P` and the data metric `M` (11-22).
- **What he disliked, what he wanted.** He wanted no precedent to constrain the choice ("This is all still in the
  planning stage, so there is no precedent to worry about", 22:24) and no loyalty to the paper ("Trying to keep
  consistency with the t4s paper's notation through this refactor is an impossible task", 21:59). Of the chosen
  scheme at 23:02: "I think this is the best so far. However, there is still great potential for confusion." His
  remedy was a battery of tensor-network drawings, one per variable; seeing seven of them, at 23:23: "This is excellent
  and further confirms that this notation is the right one. I want to lock in this new notation."
- **Why four letters and a basis won** (Claude's analysis, `NOTATION_HISTORY.md` s.6): a name can be read without a
  table; a step function's name agrees with what it returns; on a corewise point (one basis) the four bare letters
  serve with no second spelling for one array. The core-and-leg idea survived as the definition of a plain variable,
  not as a name ("a digit after a store letter also reads as a site number").
- **A test of the page**: an Opus agent, told to read only the page, drew the 21 missing diagrams. All 21 were right,
  including the cases the names exist to separate; it found 17 unclear places, all fixed (`DIAGRAM_TEST.md`).
- **A scare.** At 00:03 the maintainer feared the proposal had changed the algorithm: "This is making me worried that
  we somehow changed the probing algorithm in this proposal process ... There should be only one tilde variable of a
  type". It had not: the drawings showed one term of a sum, and "seed" meant two things. Checked array by array against
  the library; at 00:12: "Ok, understood. The terminology and looking at the diagram confused me about the tildes."
  The diagrams' titles were reworded.
- **Reversal in twenty minutes**: 00:03 "I would prefer to have separate step functions"; 00:23 "There is no need for
  extra step functions if they literally do the exact same things with different arguments."
- **Mechanical renaming would have inverted meaning**: the reject row `mu + mu_dot` of the arrow checker becomes
  well typed under the new names (the rejected sum is `mu + mu_R_dot`); the survey flagged it as "critical"
  (`SURVEY.md` 1.2 item 1). The round-1 reviewer still found three false statements (B1 to B3).
- **The cost of the propagation**: 2026-11-16 00:00 to about 02:00, plus phase B; agents: one diagram agent, one
  survey agent, an editor and a reviewer for two rounds, a doc editor and a doc reviewer, then four doc-sync agents and
  one audit agent. 103 findings; 320 and then 406 quoted spans checked to survive; 316 lines of recorded output with no
  number changed.
- **Lesson from the Claude doc**: syncs that carry only the diff between two commits never see older drift
  (`DOC_SYNC_2fd9d05.md`: "a difference older than the first of those commits was never seen"). The mirror was
  abandoned three days later.
- **Lesson from the arrows**: the store rename of 2026.5.0 had already swapped "up/down" from direction to position;
  the maintainer accepted reintroducing direction in drawings: "It's a risk that is worth it in my opinion" (05:47).

## 7. Doubts

### 7.1 Are `SAMPLE_VARIABLES.md` and `TYPE_CATALOG.md` still true of the code?

Checked against `t3toolbox/backend/sampling_variables.py` (module docstring, the declared graph, `HeldVariables`),
`sampling_definitions.py` (`__all__`, docstring), `sampling_steps.py`, `jets.py`, `probing.py`, `docs/glossary.md`, and
`grep -rn` over `t3toolbox/`. 30 entries:

| # | Entry (where) | The document says | The code says | Verdict |
| --- | --- | --- | --- | --- |
| 1 | `mu`, `nu`, `nu_L`, `xi`, `eta`, `eta_D` (SV 5.1) | names, recurrences, starts | same names and recurrences (graph rows; `sampling_steps.py` docstrings) | current |
| 2 | `xi_U_dot`, `mu_R_dot` (SV 5.2) | frame's dots | same (rows with `variations`) | current |
| 3 | `xi_dot`, `mu_dot` (SV 5.2) | raw dots | same (rows with `core_directions`) | current |
| 4 | `nu_L_dot`, `eta_D_dot` (SV 5.2 "One dot") | one variable in two forms | public route names over private `_raw.*`/`_frame.*`; raw wins when both given (O-12) | current, code adds detail |
| 5 | the six tilde names (SV 5.3) | names, recurrences | same | current |
| 6 | the four tilde-dot names (SV 5.4) | names, six-term recurrences | same | current |
| 7 | corewise names (SV 9) | table of eight bare names | identical table | current |
| 8 | `z` two routes (SV 6) | through `D`, or `Vc` | same (two rows) | current |
| 9 | `Jp` (SV 6) | frame form only | frame route plus a raw route | current, incomplete |
| 10 | `JtJp` (SV 5.3, 6) | the transpose applied to the weighted `Jp` | also from a held `Jp` (`held:Jp`, P12); the transposes use it for `c` | current, incomplete |
| 11 | `V_tilde`, `H_tilde`, `V_tilde_dot`, `H_tilde_dot`, `g`, `Kp` (SV 6) | definitions, shapes `C + core` | same; `V_tilde` reads a private short node; `sum_over_samples=False` keeps `W` | current |
| 12 | `Jp_norm_sq` (NH 8) | renamed from `Jp_sumsq` | `Jp_norm_sq`, `K + C` | current |
| 13 | jet group letter (SV 7, banner) | `J + W + [K] + C + (size,)` | `P + W + [K] + C`; `J` is the Jacobian only (M0, `64465d8b`; glossary "Symbols") | **stale** |
| 14 | input jet sizes (SV 7, banner) | `J_in_i` | `F_in_i` (0 hits for `J_in`) | **stale** |
| 15 | the seed (SV 5.3, 6; TC 3, 5) | "weighted residual", `omega^2 r` | `turn(block_weight**2 * full_weight**2 * r)`, the data metric at `gamma = 1` (K1, M1) | **stale** (weights renamed) |
| 16 | the transposes' argument (SV 5.3 "the library's `ztildes`"; TC 6, 12) | `ztildes`, "a residual of the type of `z`", dualized inside | `c`, an element of `Y`, no metric applied (M4, `2ac0013c`); `ztildes` 0 hits in code | **stale** |
| 17 | "the library today" (SV 5.3, 10, "Four things to watch" last bullet) | `mus`, `tau_tildes`, `sigmas`, `dxis`, `_tau_tilde_step`, ... | all deleted at K0 (0 hits each) | **stale** (now 2026.5.0 history) |
| 18 | `w_tilde` shape (SV 7) | `F + W + [K] + C + (N_i,)`, `K` when made from `Jp` | public `w_tilde` has no `K`; the `Jp`-made seed is private `_Jp.w_tilde` | **stale** (minor) |
| 19 | entries input (SV 7) | an integer `index`, `(d,) + W` | ragged: a tuple of `d` integer arrays of shape `W` (one array refused); uniform `(d,) + W` (K3) | **stale** (minor) |
| 20 | `affine_jet(ww, pp)` (SV 7) | the line `w + s p` | `jets.affine_jet(ww, *directions)` | current |
| 21 | readout (SV 6; TC 3, 11) | SV "corner coefficient"; TC "top coefficient" | "corner" | SV current, **TC stale** |
| 22 | jets (TC 1, 3, 11 points 4-6) | `R`, jets of order `n` in one `s`; "affine" leaves with two coefficients | multivariate box `F`; leaves of the input's sizes clipped to `F` | **TC stale** (never amended for the generalized jets) |
| 23 | spaces (TC 1, 2) | `N`, `XD`, `XU`, `AL`, `AR`, `R`, `R*` | `P`, `P*`, `V_i`, `Y`, `Y*`, `X`, `X*` (glossary; signature comments; `tests/_typing_laws.py`); no `XD`/`AL` anywhere in code, tests or docs | **TC superseded** (network variance is dev-only) |
| 24 | `r_block_sumsq` (NH 8) | "a plain sum of squares, unweighted" | `<r, M r>` per block, weighted as `f` (M3, `4e918692`) | **stale** |
| 25 | weight inside the engine (TC 6) | "Whether it belongs there is 3.6" | decided (3.6, 2026-11-16 01:04); engine reads `block_weight`, `full_weight` | **stale** |
| 26 | seven term functions (SV 4, 10 "Unchanged") | functions | docstring names only; every term is a `jet_contract` call | current as notation |
| 27 | the check (SV status line; TC status) | `sample_variables_check.py`, `type_catalog_check.py` | the first calls removed library functions; the library's tests now check against `sampling_definitions.py` | **stale** claim |
| 28 | SV s.11 first bullet | which spellings a corewise call accepts: "still open" | unknown there (O-13), and SV s.9 itself says decided | **stale**, self-contradicting |
| 29 | centers (SV 1) | inconsistent centers are an error in safe mode | the engine takes `Vc` only and checks nothing numerical | unclear (item 15 of section 5) |
| 30 | multiplier rows per kind (SV 8) | rows 1, 3 probe only | same (`sampling_definitions.py` docstring) | current |

**Verdict.**
- **`SAMPLE_VARIABLES.md`: keep after a named set of corrections, then fold in P19.** Its core (the naming rule, the
  taxonomy, every definition as a recurrence and as a subnetwork, the one-dot argument, the multiplier pairings, the
  corewise names) is still exactly what the code implements, and it is the only plain-prose statement of the
  *subnetwork* definitions and of the reasons, which `docs/sampling_variables.md` is planned to grow out of. The
  corrections: entries 13-19, 24, 27, 28 above (in practice: s.7 rewritten in the code's `P`/`F_in`/type notation, or
  pointed at the `sampling_variables.py` table; s.5.3 and s.10's library column relabelled "2026.5.0"; s.11 trimmed; the
  check line replaced by the tests). For shapes and types the code's docstring table is already the better reference.
- **`TYPE_CATALOG.md`: archive; let the code docstrings, `docs/glossary.md` and `tests/_typing_laws.py` be the
  reference for types.** Its type system (network spaces, one-variable jets, `omega`, `ztildes`, "top coefficient")
  predates the generalized jets and the M arc, and was never amended. Before archiving, fold its sections 8 to 12 (the
  arrow convention 9.5, the "flip is not a Riesz map" analysis, the multiplier reading of tilde jets, decision 2.4's
  reasoning) into the plan for `docs/sampling_variables.tex`, which lists "the arrows" and "the adjoint variables".
- **`NOTATION_HISTORY.md`: archive**, kept findable; its section 1 table is the decoder for every note older than
  2026-11-16. Its section 8 is stale on `r_block_sumsq` (entry 24).

### 7.2 Other doubts

- **Who decided the corewise `(B, G)` argument (2026-11-16 16:55), O-13 and 3.3?** The page says "decided" without
  naming who; the decision logs (other surveys) should say.
- **`SAMPLE_VARIABLES.md`'s banner claims "The names and the definitions of the variables did not change"** with the
  generalized jets. True of the variables; but the input `w` lost its `pp` partner and the affine group, so older texts
  that speak of "affine variables" (`TARGET_DECISIONS.md` 21:57 note, "`w`, `xi`, `xi_dot`, `xi_U_dot`") describe a
  retired concept.
- **`TYPE_CATALOG.md` s.2's first rule ("the letter fixes the variance")** and s.8's correction ("the letter fixes the
  direction of travel; with or against the arrow is fixed by the basis") coexist in the file; `SAMPLE_VARIABLES.md` s.7
  states both readings. Not contradictory once read together, but a consolidated text should state only the s.8 form.
- **`DESIGN_AFTER_REVIEW.md` 4.2 and 10.3** (outside my set) still say the keyword `core_direction` "is not confirmed"
  (`DESIGN_AFTER_REVIEW.md` lines 236, 600), while `PART1_PLAN.md` N2 settled `core_directions`.
- **The Claude doc's "Sample variables" tab** was checked equal to the file only by byte count and spot checks (the
  export came as base64; `DOC_EDIT_REPORT.md`, "Sample variables"); `DOC_REVIEW_r1.md` later found 0 word differences.
  Moot if the doc is retired.
- **Counts quoted in `TYPE_CATALOG.md`** (424 contractions, 176 sums, 22 step functions, 60 terms, 30 arrays) describe
  the prototype `jet_steps_check.py`, not the engine (which has more rows: short nodes, twins, apply's own steps).
- Hash `89ac203f`, cited as the base of `PROPOSAL.md`, resolves to "dev: timing plan draft 4" (2026-11-13): the library
  commit the proposal was written against, not a commit of the proposal. Every other hash cited in the reviews resolves
  to the commit described (after the author rewrite of 2026-11-16, `COMMIT_HASH_MAP_2026-11-16.md`).
