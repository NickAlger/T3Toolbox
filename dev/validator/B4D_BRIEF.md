# Stage B4d: the frontend of frames and tangents

_2026-12-16, by the orchestrator. `B4_BRIEF.md` holds the rulings (stacks, spaces, boundaries, "an object is given whole", the
four classes of inputs) and applies whole; its talk of comments now reads as annotations. The form: the last sections of
`ANNOTATED_DESIGN.md`; the model: `t3toolbox/tucker_tensor_train.py`; the way of working: `ANNOTATED_C_BRIEF.md`, "What is done to a file",
"What holds it", "Working". The maintainer is away; what would be his decision is left as it is and listed._

**Files**: `t3toolbox/tangent_vectors.py`, `corewise_vectors.py`, `manifold.py`: their ragged classes and methods, whole. The uniform
classes in the last two wait for B5, the sampling methods (`probe*`, `apply*`, `entries*`) for B6 as to **parsing**, but a
signature in a converted file states its types in annotations all the same, the sampling methods too, as in the model.

## Two parts, one implementer each

### B4d-1: objects inside objects, and `tangent_vectors.py`

- **The classes state their types on their fields.** `T3Frame` and `T3FrameWeights` as `TuckerTensorTrain`. `T3BasePoint`, `T3Tangent` and
  `T3Cotangent` hold a frame and a pair:

      frame:        T3Frame
      coordinates:  Tuple[
          Annotated[Tuple[NDArray, ...], Spec(name='V', len='d', elm_shape='K+C+(nU[i], N[i])')],
          Annotated[Tuple[NDArray, ...], Spec(name='H', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
      ]

  The pattern nests already (`_states_pattern`, `_annotation_members`). What is missing is the value: an object is taken apart to the
  same depth (`_Object`, `_fields_of`), each inner object refused if it is not of its class. The space (`X`, `X*`) belongs to the
  subclass and not to the shared base class: find the simplest honest way to state it (the subclass restating the field's
  annotation is one), or leave it to the docstring and say so.
- `other: 'T3Tangent'` has the letters of `self`, `K` included. Where a method allows another `K`, or other ranks, they have to be
  written out; that has no form yet for a nested field. Only if a signature here needs it, build the smallest one: a `Spec` by the path of
  the part, `Spec(name='coordinates.V', ...)`, for the parts that differ, the rest keeping the class's letters. If none needs it, do not.
- "Two tangents at the same frame" is a numerical check (`_check_same_frame`) and stays what it is.
- The refusals of wrong containers name the class and the field as a user writes it: `v.frame.down_tucker_cores[1]`.
- Cost: constructing a tangent and adding two are hot in the optimizers. Measure before and after (d = 3 and d = 10) and report;
  above a factor of 1.5 on construction or `+`, look for the cause before accepting it.

### B4d-2: `corewise_vectors.py`, `manifold.py`, and the sharing functions

- The ragged corewise classes as above, at a T3's cores: `K+C+(n[i], N[i])`, `K+C+(r[i], n[i], r[i+1])`.
- `manifold.py`: the geometries serve both layers with one method. A method that takes either layer's object states the ragged class and
  the uniform one in a `Union`; the parser cannot tell two classes apart by shape, but it can by class. If that is a small addition,
  make it; if the uniform class states no types yet (it waits for B5), the method parses its ragged branch and the rest waits.
- **The three sharing functions change names and arguments** (the table in `B4_BRIEF.md`, decided by the maintainer): all callers, docs and
  how-do-I pages; `CHANGELOG.md`; no alias. Twins for B5 are proposed, not made.
- `tests/test_boundary_rule_frames.py::test_a_closing_array_raises`: pin the `TypeError`.
- In `tucker_tensor_train.py`, `core_directions: 'cv.T3CorewiseTangent'` and the returned cotangents can now be read: take them up.

Each part ends as in `ANNOTATED_C_BRIEF.md`, and reports the tables of inputs newly refused or accepted, for the check-in.
