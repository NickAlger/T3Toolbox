# Stage B5: the uniform layer states and parses its types

_2026-12-16, by the orchestrator, while the maintainer is away. Read first: `CLAUDE.md` ("Ragged and uniform");
`docs/uniform_equivalence_contract.md`, `docs/contributor/uniform_internals.md`, `uniform_polymorphism.md`; `PLAN.md` 3.6 and 9;
`A1_DESIGN.md` on uniform patterns and `pads`; then the form and the way of working, which apply whole: the last sections of
`ANNOTATED_DESIGN.md`, `docs/contributor/signature_style.md`, `ANNOTATED_C_BRIEF.md` ("What is done to a file", "What holds it", "Working"),
the four classes of inputs in `B3_BRIEF.md` rule 1, and the rulings in `B4_BRIEF.md`. Models: `backend/algebra/t3_linalg.py`,
`tv_operations.py`, `tucker_tensor_train.py`, `tangent_vectors.py`._

## Goal

Every function and class of the uniform layer with implicit type constraints states them in its annotations and opens with a parse.
The numbers do not move, on the real entries or in the padding.

## The maintainer's word on this stage

"The padding is tricky and I can imagine possible traps. So if this starts to lead to complications during the implementation we
should revisit it rather than barreling on." So: where a uniform signature cannot be stated simply, or a parse would need a new rule
about padding, **leave that function as it is, say why in the report, and go on**. New rules or guards for padding are his decision.
A partial stage with a clear list is a good result.

## How a uniform object is stated

- The `.data` tuple, spelled out, the masks a named tuple inside it. `Spec(name='masks')` beside a `Tuple` gives the inner tuple its
  name: the one addition the parser needs (a `Spec` with a name alone, allowed only beside a tuple of parts).

      x: Tuple[
          Annotated[NDArray, Spec(name='tucker_supercore', len='d', elm_shape='C+(n[i], N[i])')],
          Annotated[NDArray, Spec(name='tt_supercore',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
          Annotated[Tuple[int, ...], Spec(name='shape', value='(N[0],...,N[d-1])')],
          Annotated[
              Tuple[
                  Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', len='d',   elm_shape='C+(n[i],)')],
                  Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', len='d+1', elm_shape='C+(r[i],)')],
              ],
              Spec(name='masks')
          ],
      ],

  It must give the same pattern object as `UNIFORM_T3` (`algebra_types.py`), and the frame's the same as `UNIFORM_FRAME`.
- The aliases `UT3Data`, `UFrameData`, `UT3WeightsData`, ... leave the signatures (his ruling: spelled out, no alias). **Measure what
  this costs in lines and report it**: it is the place where the ruling weighs most, and he will want to see the number.
- The classes state their types on their fields, the mask holders (`UT3Masks`, `UT3FrameMasks`, ...) as objects inside objects, as
  B4d built them. A class whose constructor refuses more than shapes (masks boolean, `0 <= N[i] <= N`) keeps those lines.
- Family letters are the true sizes; an array axis written with one is padded (`s.pads`). Two objects whose padded widths differ are
  not a mismatch unless the operation contracts slot with slot. True ranks are counts of mask values and are not in the parse.
- A function the two layers share keeps `RaggedOrUniform`, without masks.

## Parts, one implementer each, each committed before the next

| Part | Files |
|---|---|
| **B5a** | `ut3_*.py` (constructors, conversions, linalg, masking, operations, orthogonalization, svd) and `uniform_tucker_tensor_train.py` without `PackedVectors` and the sampling methods' parses (B6; their signatures are stated all the same) |
| **B5b** | `ufv_operations`, `ufv_conversions`, `ufv_masking`, `uniform_padded_frames` |
| **B5c** | `utv_operations`, `uniform_tangent_vectors.py`, the uniform classes of `corewise_vectors.py`, the uniform branches of `manifold.py` |

## Known in these files

- `ut3_linalg.py` (the corewise transpose): unstacks and restacks to hand a tuple and a supercore to a ragged kernel that now checks for
  one form. Repair the path so that one form goes through, if the numbers stay bitwise the same; else say why not.
- `_one_form` in `tt_operations.py` exists for that path: when the path is repaired, `tt_zipper_*` can parse first (their entries in
  `WITHOUT`), and it goes.
- `UT3Frame.from_t3frame` and `UT3Tangent.from_t3tangent` pad `rL` to different widths for one ragged frame. Not to be settled here: a
  parse must accept both, or be left out.
- `t3_weights_consistent` and its uniform twin answer `False` for a misfit: predicates, their call inside a `try`.
- On the uniform layer weights must be stacked (the maintainer's lean, OUTCOMES); check that the tools for stacking exist before
  refusing unstacked ones; there is no `UT3Weights.stack` today. If there is no way for a user to stack, accept as today and report.
- `require_open_or_size_one` replaces `fv_require_legs_open_or_size_one`, whose last callers are here.
- The uniform twins of the three sharing functions take their names and arguments from the ragged ones where that is natural
  (B4d's proposal): propose, and make the change only if it is the same change.
- Nothing is promised about padding, and some functions fail on nan in it: known, not to be repaired here.

## Checks, besides those of `ANNOTATED_C_BRIEF.md`

- Old against new, bitwise, **whole arrays**: a parse must not change the padding either. With junk in the padding, stacks `C` and `K`
  empty and not, ranks that vary across the stack, and pads wider than any rank.
- `tests/test_dispatch.py`: masks are static under jit; a parse runs while tracing and must not read a traced value.
- The cost of a parse on hot paths (the metric, the retraction, `+`), eager and under jit, before and after.

## Added on 2026-12-16, for B5b: `LiftFactors` and `SharedFrameData`

The maintainer asks whether the two layers can have one form (OUTCOMES, "After reading the night's transcript").
- **`LiftFactors.bond_pinvs`** has `d - 1` factors on the ragged layer, the interior bonds' `T_i^{+eps}`, and `d` slots on the uniform one,
  whose last is a pass-through (an identity at the last boundary), so that one contraction runs over all the modes. Proposal: `d` factors in
  both, the last the identity of size `rR[d]`: `len='d', elm_shape='C+(rR[i+1], rG[i+1])'`, with `rG[i] = rL[i]` for `i < d` and
  `rG[d] = rR[d]`, the family that `tv_corewise_lift` already uses for the point's bonds. The ragged lift then loses its special case at the
  last site. `bond_svals` has `d - 1` in both already. Check the numbers (the ragged last core is multiplied by an identity: the same
  bits), the checks on the number of factors in `tv_operations.py` (the lift and its transpose), the tied factors, jax's pytree, and
  that both layers' classes of regularization still read what they did. If it comes out awkward, stop and say so.
- **`SharedFrameData`** has one array or tuple for each nontrivial group, in both layers, and its `centers` a tuple in a tuple. Look at what can
  be stated on the fields, and at whether `layout` is needed once the arrays say their form. Propose before changing it.

## Added on 2026-12-18

- **Uniform objects stay spelled out in the backend** (the maintainer, asked with B5a's count of lines: "Please spell it out in the backend. This is
  helpful to me."). No class or alias for the raw uniform tuple.
- **Masks are numpy arrays, outside `jit` too** (his decision): `HOST` refuses a concrete jax array as well as a traced one.
- **Returns state their structure** (`RETURNS_BRIEF.md`, built for the ragged layer and the uniform T3): a class's name alone means the letters of
  `self`, other ranks are written out, and test mode reports a stated return that a call leaves unchecked ("returns not checkable"). B5c does this for
  the uniform frames and tangents as it converts them; on a padded axis a sum of families is stated and not checked.
- B5a's scripts and the old-against-new harnesses were in the laptop's scratch folder, which a reboot cleared: write what you need again, in
  `/media/nick/Expansion/t3toolbox_work/<part>`, which stays. The method: record the calls of each function while the tests run, replay them with
  altered arguments on a copy of the old module (`git show HEAD:path`) and on the new one, compare whole arrays bitwise and the types of exceptions.
- The `ut3_*` functions of `sharing.py` belong to B5b.

