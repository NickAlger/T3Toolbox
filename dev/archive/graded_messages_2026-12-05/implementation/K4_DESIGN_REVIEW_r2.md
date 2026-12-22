NOT YET

# K4 design review, round 2

Second reviewer (Claude), 2026-12-02 night, on `graded-messages` at `35460794`. Reviewed: `K4_DESIGN_NOTE.md` (revision
3), `K4_DESIGN_RESPONSE_r1.md`, `k4/prose_edits.md` (revision 3: §0, §1's fitting part, §3's `unpack`, §4.1's first
three texts, §4.7, §4.9, §5 closely; the rest of §4 by running it), `k4/prose4_apply.py`, `k4/text_scan_2b4965ae.txt`,
`k4/f14_scan_record.txt`, the prototype `proto_edit.py` + `_r1` + `_r2` + `_r3` rebuilt from `git archive HEAD` in my
scratch (`scratchpad/k4_reviewer2/proto3/`; with §4 pasted, `proto3t/`). My plan: `k4/REVIEWER2_PLAN.md`.

**Verdict: NOT YET, on two small should-fix findings** (S1: `pack` still reaches the backend's raw `IndexError` on a
legal batch; S2: `PackedVectors.allclose` is not traceable, unlike the library's other `allclose`, and its test oracle is
another criterion). Each needs a sentence in the note and a test row; a short round 3 is enough. **Every finding of round 1
is resolved, and so are my five preparation points.** The texts of §4 are good: the module doctests pass and every claim
I tested holds.

---

## 1. What I ran (all on `proto3t`: the prototype with §4 pasted by `prose4_apply.py --proto`)

| check | result |
|---|---|
| `r2_old_pins.py` (35 old-form rows; the fitted dense tensor) diffed against `r2_pins_v265.npz` (2026.5.0) | **every row that ran in 2026.5.0 gives its tensor (rel. < 1e-10), the mixed `(packed ww, ragged pp)` among them (P-2)**, except the three adam rows (6.7e-4: P-5, the branch's, base = prototype bitwise); the rows 2026.5.0 refused are refused, the `N`-mismatch ones by T1 with `newton_cg:` in front (P-3) |
| `pytest --doctest-modules t3toolbox` | **338 passed** (every module, the §4 texts included) |
| the pages `uniform_equivalence_contract.md`, `glossary.md` (§4.8 applied), `sharing.md`, `entries_apply_probe.md`, `fitting_and_optimization.md` (`python -m doctest`) | all pass |
| §5's passage, extracted and run | 35 examples, pass |
| `k4_refusals.py` | 213 / 219, unchanged from revision 1: the 6 are rows designed but not prototyped (U7, the ragged `c`'s O5, the backend `repr`), P4's choice, round 1's bad fixture |
| `r2_fresh.py` | every property row ok; the one FAIL is P-4's per-leaf `in_axes`, now documented as refused. `unpack()`: 20 / 20 round-trip laws |
| the §4 texts added to the tree (`diff -r`) | no line over 120 columns; no slice, part, decision or prototype named; the "mirror" lines left are the backend's and true until K5 |
| the text scan's 37 backend lines, and my own grep of `backend/` for sentences about the frontend's packing or batch | none made false by K4 (`backend/fitting.py:97` "the frontend calls `check` where a batch enters" stays true: the frontend batch's `check` runs the backend's) |
| F14: the implementer's 69 selected nodes against my static scan's 15 direct sites | all 15 of mine are among the 69; the shim finds one masked node, as round 1 did |
| a few claims of the texts on the prototype | the entries `IndexError` (numpy, a positive or negative coordinate out of range) and a negative coordinate counted from the mode's own size are true; the junk-padded `unpack` drops the junk |

No suite run: nothing in the design needs one before the build. Part A's own run is the build's.

## 2. Round 1's findings and my preparation points

- **F1: resolved.** Measured above against 2026.5.0's own record, row by row. §5.1 item 9's pins cover the same forms and
  **no adam row** (the implementer's `released_fits.py` pins adam on `UNIFORM_COREWISE` only, where the branch agrees
  with 2026.5.0 to 2e-11), so nothing of P-5 is pinned. Say so in item 9 (minor M5).
- **F2, F7: resolved** (§5.2 by flow; §7.1 on the real modes, and my `k4_values_record.py` gives 105 / 105 bitwise on the prototype).
- **F3: resolved.** One wording ("Its padding may hold any finite value; it does not reach a real entry"), and the
  class docstring's longer form says non-finite is not guarded. Grepped: no text promises more. The only "never read"
  sentences, about the directions' padding, are today's texts, unchanged.
- **F4, F5, F6: resolved** (`data_metric` selects; a packed batch is checked at entry; `eval_shape` passes on all three
  kinds, `r2_fresh.py` §B).
- **F8 to F13: resolved in the texts** (U7, O5, E5 now naming `batch.unpack()`, the passage, the annotations, "unread").
- **F14: resolved** (the scan made; my cross-check agrees). One rule for part T is added below as M3.
- **P-1: half resolved: S1.** **P-2, P-3, P-4, P-6: resolved** (the passage now has the open grid and checks the
  stack's values; T1 carries the optimizer's name; the `vmap` sentence; the mixed derivative form is pinned).

## 3. Findings

### S1 (should fix). `pack()` with `N=None` still reaches `pack_batch`'s raw `IndexError` on a legal batch

- **Place:** note §3.5, the bullet "A batch with no per-mode member" ("the frontend never reaches it"); prose §0 B7n.
- **Evidence:** B7n covers only a batch with no per-mode member at all. A probe batch with a `y` or a full weight and
  no sample is legal (for `data_metric`), yet `LeastSquaresBatch('probe', (), None, y).pack()` and the same with only
  `full_weight=` raise `IndexError: tuple index out of range` on the prototype. The cause is `pack_batch(batch, N=None)`,
  which reads `N` off `batch.sample`. With `N=6` both pack, and `unpack()` gives them back.
- **Resolve:** the frontend `pack` already reads the members' widths, so it passes `N = max(widths)` when `N` is
  `None`. Then the backend's `IndexError` really is unreachable from the frontend (and stays K5's), and the note's
  sentence becomes true. Add a test row: a probe batch of `y` only, and of a full weight only, round-tripped at
  `N=None`.

### S2 (should fix). `PackedVectors.allclose`: its return type, its traceability, and its test's oracle

- **Place:** prose §1 (`-> bool`), §4.7; note §5.1 item 1 ("`allclose` against `np.allclose` of the unpacked modes").
- **Evidence:** `UniformTuckerTensorTrain.allclose` returns an array (0-d, or `stack_shape`) computed with `xnp`, and
  it runs under `jax.jit` (measured: `jax.jit(lambda a, b: a.allclose(b))(ux, ux)` is `True`). The designed
  `PackedVectors.allclose` returns a Python `bool`, and the prototype's `float(np.sum(...))` raises
  `TracerArrayConversionError` under `jit`. That breaks the library's convention (CLAUDE.md: infer numpy or jax from
  the inputs). Separately, the test's oracle `np.allclose` is elementwise. The documented criterion is one
  norm-relative test, `||a - b|| <= atol + rtol * max(||a||, ||b||)`, and the two disagree in general (a small change in
  one entry of a large vector). A test against `np.allclose` checks another definition. Also, the class cannot tell its
  `C` axes from `W` or the jets. So its single verdict over all leading axes differs from the uniform tensor's per-stack
  verdict, and the docstring should say so.
- **Resolve:** return a 0-d array computed with `xnp` (the caller reduces with `bool(...)`, as for the tensor's), or
  keep `bool` and state that it is eager-only. Write the test's oracle as the norm formula on the unpacked modes. Add
  one clause to the docstring: "one verdict for the whole object, its stacks included".

### Minors

- **M1. Part A's interim wording is a template.** "`ww` may also be a `PackedVectors` ...". It does not say what A
  writes for `c` (`probe_corewise_transpose`, `probe_corewise_hessian`, `UT3Tangent.probe_transpose`) or for `scales`
  (does part A's `unscale_coordinates` take both forms?). The entries methods are unchanged in A. Write the variants in
  one line each, or let the step script generate them. Part A's review checks each against A's tree.
- **M2.** `pack`'s and `unpack`'s docstrings do not mention B7n. One clause each.
- **M3 (a rule for part T).** A converted test whose subject is the **engine's** structural check on a packed operand
  (`d`, `N`) now meets the frontend's U4 / U5 `ValueError` first, which is the same type. The shim looks at `TypeError`
  only, so this kind of masking is outside the F14 scan. The rule: such a test keeps its subject by matching the
  engine's words (a regex), or by calling the twin on `.array`. Part T's review checks the `assertRaises(ValueError)`
  sites it converts (`r2_masked_scan.py --all` lists them).
- **M4.** The old form on a **ragged** start given a packed sample now raises B1, which names the frontend batch the
  user never built. 2026.5.0 raised a raw broadcast error, so this is better, but it is still odd. Optional: T1's
  translation could say "the old call form takes a ragged sample on a `TuckerTensorTrain`".
- **M5.** Note §5.1 item 9 should say in one line that K4 pins no adam-on-manifold number of 2026.5.0 until the
  investigation of P-5 is settled. Today none is pinned.

## 4. The batch's `unpack()` (decision 120)

- **The contract and docstring agree with the prototype**: the packed per-mode members unpacked; the index through
  `unpack_index`; every other member the same object; a drawn batch stays a draw; views on numpy, which the text says;
  traceable; jet sizes come back at the largest. Its doctest runs. **The laws as §5.1 item 4 writes them are tested
  against written-out members, not against `pack` alone, so they are independent oracles.** My 20 rows agree on every
  kind: `b.pack(N).unpack() == b`, `p.unpack().pack(N) == p`, `unpack` and `take` commute, `jit`.
- **A batch ragged already → `TypeError` (B7u): I agree.** With G3 and the arc's no-mirror rule, an operation whose
  output form depended on its input form would be the mirror again. The case is symmetric with `pack` on a packed batch
  (B7). A user always knows the layer of the point the batch is for, so returning the batch itself would buy nothing.
  `TypeError` (a wrong container) follows decision 85(c).
- **B7n:** right for a batch with no per-mode member, but see S1. **E5** names `batch.unpack()` (prose §0, prototype).

## 5. `allclose` and `corewise_equal`

The semantics are right: real parts only, the padding and `N` not read (the doctest shows `N = 5` against `N = 8`:
`True`, and `corewise_equal` `False`); other mode sizes raise. `corewise_equal` is bitwise, `False`, and never raises.
The return type and the oracle are S2. §5.1's "true with different padding" row should write junk into one object's
padding (not just a different `N`), since padding junk is the case the method exists for.

## 6. The parts (§7.1), and what part A's build review checks first

**Part A is reviewable alone.** It is additive except for the export switch, its texts are only what is true of A's
tree, and its expected state by node is a run (`K_BRIEF.md` §5: expected red is recorded by a run, never predicted).
**For a sign-off this is acceptable:** the design names the one class that can go red (a frontend-name batch rebuilt by
a backend function) and the two nodes the full prototype shows. Part A's review must have that run before anything
else. In order:
1. part A's `-v` run on A's tree against the base's per node (the red list, every red node in the export-switch class);
2. the round-trip laws, B7 / B7u / B7n, S1's row, `allclose` per S2, run with junk in the padding;
3. the interim docstrings (M1), each true of A's tree, and no "mirror" sentence stated as permanent;
4. `PackedVectors` under jax (`r2_fresh.py` §A, §B), and `k4_frontend_check.py --mode k4` on A's accepting methods;
5. nothing of part R in A (no refusal yet: today's forms still run, by `k4_released_rows.py` on A's tree: 0 changes
   against base).

## 7. For the orchestrator

- No ruling is needed for S1 and S2: they are the design's own fixes.
- **P-5 is outside K4.** K4 pins nothing of it (M5).
- The verdict should turn on a short round 3 (S1, S2 and the minors' sentences), reviewed against this file.

Nothing is left running. Scratch: `scratchpad/k4_reviewer2/` (`proto3/`, `proto3t/`, `out/`).
