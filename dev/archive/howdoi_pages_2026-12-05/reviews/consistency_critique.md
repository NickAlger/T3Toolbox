# Critique of the consistency pass and its fixes

Date: 2026-12-05. Scope: every change in `docs/howdoi/` and `examples/howdoi/` between the branch
`howdoi-docs` and the working tree (19 pages and 5 programs changed; `weights.md` and
`reproducible.md` unchanged), plus a light review of the regrouped `index.md`.

Evidence was run against the two read-only exports (the released library and the refactor head),
mostly on Python 3.11 / numpy 2.x / jax 0.10; the claims flagged below were also run on
Python 3.9 / numpy 1.22 / jax 0.4.30. Scratch scripts were kept outside the repository.

## Guard

`check_howdoi.py` (no `--update`) on all 19 changed pages, in all four combinations (released and
refactor-head export × current and oldest Python): **every page prints "ok"**. On the oldest Python
`outside_tools_optax.py` is skipped, because optax is not installed there; that is expected.

## Fixes of fact: verified

Every fix below was re-run on inputs other than the page's own, on both exports.

- **A-C3 (marginals.md, uniform tangent integral).** The recipe holds beyond the page's input. On
  shapes `(10, 11, 12)`, `(4, 5, 6, 3)` and `(7, 8, 9, 6)`, seeds 0 to 2, and a stacked
  `(4, 5, 6, 3)` with `stack_shape=(2,)` (against an unstacked weight T3 and against a stacked one):
  `uu.to_ut3().inner(uW)` is `False` against the dense integral (the value is 0 to within 1e-16), and
  `uu.to_ut3().squash_tails().inner(uW)` is `True`. The backend recipe gives the same results, and
  so does the oldest Python. The ragged path (`u.to_t3().inner(W)`) is right without anything extra.
  So the "wrong" line shows the trap accurately. The trap is specific to `to_ut3` output: there the
  boundary TT slot sits mid-padding (left boundary mask `[F F F T F F]`, while `tt_ranks` reads
  `[1 6 4 1]`). An ordinary uniform T3 with boundary ranks 2 and 3 (`from_t3(w, squash_tails=False)`)
  gives the right `inner`. `t.norm()` is wrong on the same object too, which matches checking.md. The
  table cells now match the code.
- **A-C2 (marginals.md, backend `W`).** `t3_inner_product(y, t3_from_canonical(...))` and
  `ut3_inner(t3_to_ut3(y), t3_to_ut3(t3_from_canonical(...)))` match the dense integral on 4 modes:
  `True True`. But see finding 3: no program on the page runs this.
- **A-C1 (the gauge wording on arithmetic.md:439, checking.md:359, outside_tools.md:9).** Shapes
  `(10, 11, 12)` and `(4, 5, 6, 3)`, seeds 0 to 2, both exports. Coordinate inner product (and the
  `to_vector` dot) against the Hilbert-Schmidt inner product: both gauged `True`; one gauged and one
  from `COREWISE.randn` `False`; neither gauged `False`. The same vector in two gauges
  (`project_oblique(g)` against `g`): dense equal, `allclose` `False`. All three new sentences are
  true, still read as warnings, and agree with tangent_vectors.md:275. The plural "gauged vectors"
  correctly implies that both must be gauged. Each sentence is a clause longer than before, which is
  acceptable for the gain in accuracy.
- **A-C6 (`frames_equal` on checking.md:741 and safety.md:577).** Unstacked, and stacked with padding
  wider than the ranks, both exports, both Pythons:
  - `frames_equal(f, f)` on the full uniform frame data raises `AttributeError`;
  - on `f[:4]` it is `True`;
  - `ufv_apply_frame_masks` returns a 4-tuple shaped like `f[:4]`;
  - two frames that differ only in their padding give raw `False` and masked `True`.

  The sentence is true. See finding 7 on its length.
- **A-C4 (tangent_vectors.md:842).** `UNIFORM_COREWISE.randn` variations have the point's supercore
  shapes, and `ufv_variation_masks(frame.data[5])` equals their masks, on a stacked `(4, 5, 6, 3)`
  with extra padding. True.
- **A-C5 (ragged_uniform.md, hand-made weights).** The weights are valid for `x`: they have lengths
  `x.tucker_ranks` and `x.tt_ranks`, and are positive. The spelling matches weights.md:71. The
  checks still mean what the prose says: `is_consistent_with` is `True` padded like `ux` and `False`
  with the default padding; the uniform and ragged weighted norms agree; the round trip is exact. The
  outputs are unchanged.
- **A-S1.** The methods and both backend functions take `direction` second, with default
  `'right_to_left'`, on both exports. The table now matches the page's own warning and compress.md,
  orthogonalize.md and shared_factors.md.
- **A-T5.** `UT3Masks` has the fields `tucker_edge_mask` and `tt_edge_mask` (both exports), as in
  `docs/glossary.md`.
- **A-T2, A-T3.** No "padded width" or "outer TT" is left in `docs/howdoi/`.
- **A-B3, A-B4, A-B5.** The targets exist and say what the sentences claim: rounding.md:53 and :92
  show `has_minimal_ranks` and `has_numerically_minimal_ranks`.

## Unintended changes

None found.
- Code and output blocks changed only on marginals.md and ragged_uniform.md, as the fixes list.
- Every link the branch had is still present or was deliberately retargeted. The retargets: create.md
  table and prose to the backend sections of tangent_vectors.md; tangent_vectors.md:484 to the
  section that shows `frames_equal`; marginals.md's `from_canonical` link replaced by API links; the
  See also entries that were moved and retitled; and the dropped `from_t3svd` API link.
- No statement of fact was altered by the cross-linking pass. Its one new claim, outside_tools.md:415
  ("`jax.jit` compiles functions of them"), is true and shown on the linked section.

## Cross-links

All 116 added or changed links outside the API reference were checked mechanically, on every
changed page including `index.md`: every target page exists, every `#anchor` matches a heading, and
every "How do I ...?" link text equals the target page's title exactly. I then read about 40 of them
in context: every page's in-text additions, and the See also additions of arithmetic.md,
checking.md, create.md, errors.md, numpy_jax.md, orthogonalize.md, ragged_uniform.md, ranks.md,
rounding.md, safety.md, stacking.md, tangent_vectors.md and tensor_trains.md. Most help:
- checking.md:541, transport;
- marginals.md:188, "What raises";
- create.md:106, `use_jax`;
- errors.md:449, `resize`;
- numpy_jax.md:101, numpy_jax.md:153 and numpy_jax.md:440;
- outside_tools.md:210 and outside_tools.md:416;
- ragged_uniform.md:199;
- orthogonalize.md's link to plain tensor trains.

The exceptions are findings 2 and 4.

## Findings

**1. MUST FIX: index.md, twelve stray "toctree entry: ..." lines (40, 53, 77, 127, 142, 157,
185, 199, 229, 247, 272, 285).**
These are writer notes, not content. A Sphinx build of the page renders them as paragraphs: a
scratch build's `howdoi/index.html` contains "toctree entry: <code>…tangent_vectors…</code>". They
were on the branch too, but the regrouping rewrote this page and its toctree, and they now sit on
the landing page under some questions and not others. Suggestion: delete all twelve lines. Otherwise
the regrouped index is sound:
- each of the 20 questions appears once (the same set as on the branch);
- the five groups are sensible;
- the toctree order follows the groups;
- every link resolves.

**2. SHOULD FIX: checking.md:499-501, a link that does not show what the sentence says.**
"[How do I turn the numerical safety checks on and off?](safety.md#what-each-operation-checks) shows
how to skip the checks." The target section (safety.md:197) lists what each operation checks. How
to skip the checks is in "Turn the checks off and on" (safety.md:50). Suggestion: retarget to
`safety.md#turn-the-checks-off-and-on`, or keep the target and say "lists what each operation
checks, and how to skip the checks".

**3. SHOULD FIX: marginals.md:22-27 against :371 and :431, a backend spelling with no code.**
The prose now says that in the backend `W` comes "from `t3_from_canonical` (uniform: then
`t3_to_ut3`)". Both backend programs still build it in the frontend, and :371 still says so in a
comment: `# rank-1 weights, built in the frontend`. The standard asks for every backend spelling to
have code that runs it, and this one is two calls, verified above. Suggestion: in
marginals_backend_t3.py,
`W = t3_conversions.t3_from_canonical([w[None, :] for w in ws])  # rank-1 weights`;
in marginals_backend_uniform.py,
`W = ut3_conversions.t3_to_ut3(t3_conversions.t3_from_canonical([w[None, :] for w in ws]))`.
Drop "built in the frontend", add the imports, and rerun `--update`.

**4. SHOULD FIX: stacking.md:358-361, "shows both".**
"[Batching and stacking] explains why and what to do instead, and [vmap and the stack](numpy_jax.md#vmap-and-the-stack)
shows both." The numpy_jax section shows the failure and the stacked alternative. For the reason
why, it links back to Batching and stacking. So "both" is unclear, and it promises an explanation
the target does not give. Suggestion: "... explains why and what to do instead;
[vmap and the stack](numpy_jax.md#vmap-and-the-stack) shows the failure and the stacked
alternative."

**5. CONSIDER: marginals.md:320-322, say why, or link to where it is said.**
The new lead-in says the number is wrong without `squash_tails`, but not why. A reader with
`tt_ranks == [1 ... 1]` in front of them will find "squash the tails" puzzling. checking.md:412-414
already explains it ("keeps its boundary TT rank in the middle of the padding ... `norm` returns
zero ... `inner` is wrong"). Suggestion: append "([why](checking.md#uniform-tangent-vectors))". The
same object's `norm()` is wrong too, which a reader taking integrals may also reach for.

**6. CONSIDER: marginals.md:22, uniform backend cell.**
"`utv_to_ut3(frame, u)`, then `ut3_squash_tails`, first" reads awkwardly. Suggestion: "first
`utv_to_ut3(frame, u)`, then `ut3_squash_tails`".

**7. CONSIDER: checking.md:741-744 and safety.md:577-580, the `frames_equal` sentence.**
It is true, but about twice as long as either sentence it replaced, and on safety.md it runs on
into the `ut3_sharing_residual` clause. A shorter version with the same content: "`frames_equal`
takes the four supercores and compares their padding too, so pass it
[`ufv_apply_frame_masks(frame)`](…), which returns them with the padding zeroed".

**8. CONSIDER: See also lists that have grown long.**
- arithmetic.md: 10 to 14 entries;
- tangent_vectors.md: 10 to 14;
- rounding.md: 7 to 13;
- create.md: 10 to 13;
- ragged_uniform.md: 8 to 12.

Each entry carries a note, so they are still usable. But arithmetic.md:833 and :837 have the same
note ("weighted norms and inner products") for weights.md and `../weighting.md`. Rounding.md's
tangent_vectors entry repeats the in-text link added at :389. Suggestion: merge or cut the
duplicates. Keep the rest.

**9. CONSIDER: index.md, names that differ in two places.**
- The arrow link texts and the toctree names differ for create ("Create, read and save" / "Create,
  read, save") and marginals ("Marginals and integrals" / "Sums and marginals"). The sidebar and the
  landing page then name the same page differently.
- Two bold questions differ from their page titles (both differences were already on the branch):
  modes ("of a T3" against "of a Tucker tensor train") and outside_tools (the added "(scipy, jax,
  optax)").

Suggestion: use one short name per page in both places.

**10. CONSIDER: tangent_vectors.md:842, "the supercores' shapes".**
The backend program at that point has no T3 supercores in view, so it is unclear whose supercores
are meant. Suggestion: "the point's supercores' shapes" (on shared_factors.md:807 `ux` is in scope,
so the same phrase is clear there).

VERDICT: REVISE
