# Workshop outcomes

A running record of what the maintainer decided while walking through examples with the brief
(`../fresh_look_2026-12-14.html`) as the guide. It feeds the plan document. Candidates are in the two
`candidates_*.md` files beside this one. Firmness is recorded where he gave it.

## Decisions on the brief's section 7 (2026-12-14)

| # | Decision | Answer | Firmness |
|---|---|---|---|
| 1 | `contract` exact by default, `~` where a size of 1 is meant | agreed | lean |
| 2 | alternatives, a string value and `None` in the language | agreed | lean |
| 3 | what a parse returns for a uniform object | open: ragged or uniform is to be a dimension of the type; to be confirmed on a uniform example | |
| 4 | per-mode sizes in brackets (`N[i]`, `r[i+1]`, `r[0]`, `r[d]`) in converted comments | agreed | firm |
| 5 | the `typ.Any` audit is out of the arc | agreed | Claude's call |
| 6 | functions stay split by kind | agreed | lean |

The "smaller calls" of the brief: "seem reasonable".

Also said: the matcher engine is public, for users' own code. A new name for `match_shapes` is wanted;
`match_types` (with "type pattern", module `backend/base/type_patterns.py`) was proposed and not yet answered.
A tuple-of-parts comment states its lengths (`each len=d`); the omission in 83 of 87 such comments is a habit.

## Battery

1 `t3_zeros`, 2 `left_svd`, 3 `nu_step`, 4 `tt_zipper_left_to_right`, 5 `tv_retract`, 6 `tv_to_dense`,
7 `probe_data_metric`, 8 `tv_probe_transpose`, 9 `t3_to_ut3`, 10 `fv_require_legs_open_or_size_one`.
Reserve: `t3svd`, `fv_concatenate`, `t3_absorb_weights`, `LeastSquaresBatch.take`, the engine's entry.

## Example 1: `t3_zeros` (integer arguments that carry sizes)

- **An integer argument gets a pattern matched against its value**, as an array's shape would be
  (`value=...`). Agreed, "subject to updating if we encounter unforeseen problems". `given={...}` stays for values
  that need arithmetic first (`F = order+1`).
- **A whole family is written `(N[0],...,N[d-1])`**, a bond family `(r[0],...,r[d])`. Reason: easier for a reader who
  does not know the notation; the length is the acknowledged cost. The last index states the length.
- **Sequence in, tuple out**, where possible and within reason: the parse accepts any sequence of integers and
  returns tuples, and the annotation is corrected to say `Sequence`.
- The return comment's `rLi ... rR(i+1)` on `t3_zeros` and `t3_corewise_randn` is a comment bug (one family `r`).
  No frame or tangent code calls these constructors; coordinates are made by `fv_coordinates_zeros` /
  `fv_coordinates_randn` from explicit per-core shapes read off the frame by `fv_coordinate_shapes`.
- Seen on the way: `fv_coordinates_zeros` takes a pair of sequences of integer tuples (`CoordinateShapes`); the
  value form extends to it as `len=d, elm_value=(rL[i], nD[i], rR[i+1])`, beside `elm_shape=` for arrays.

## Example 2: `left_svd` (one array over any leading axes)

- **"Any leading axes" is the word `stack`** (a lean), not a letter: `shape=stack+(i, a, j)`. Reason: the length
  hints that it is a different sort of thing from the named stacks, and that a named stack should be used where one
  exists. The anonymous `...` stays out of the language.
- **A size that no input determines may appear in a return** (the kept rank). It is bound by the returned values
  and must agree among them. Agreed.
- **A public one-array helper like this one parses**: the refusal names the argument and the axes it needs, and
  the body wants the solved values. Not a rule: "I am not sure if it makes sense in general, especially if the case
  is really trivial." Judged case by case.
- **One-off conditions with complicated logic are stated in the comment's note and checked by hand**, not put in
  the language ("I would lean against bloating the language with every kind of special case we come across").
  Here: `rtol`/`atol` given requires no stack, which `truncated_svd` already refuses.
- A size is named by its axis letter where that reads well (`stack+(i, a, j)`), since `ni` would read as a family
  at `i`. Not everywhere: in the step functions `i` is also the site, and `(ra, n, rb)` stays.
- The maintainer's remark on example 1: the `rL`/`rR` comment is seen as a bug once the comment language is formal.
  Note for the plan: the test mode alone would not flag it (two return-only families match any chain); a static
  check would, e.g. "an input binds a family that the return never uses, while the return uses families no input
  binds".

## Example 3: `nu_step` (a body that is one `jet_contract`)

- **No matcher call**: the function calls `jet_contract` at once, and the string is its parse. **Its signature
  comments stay** ("The signature comments are useful, however").
- **A step's name and space are declared by the graph's rows**, not in the step's signature. Agreed.
- **Jets.** The maintainer's reading, confirmed in `jet_contract`'s docstring: every operand whose term has `P`
  has the same number of jet axes (`lens.P`); their sizes may differ per operand; the return's jet sizes are
  `order + 1`. His principle: **"we parse and check as much as the mathematics allows."**
- **`[K]` carries no information where `K` may simply be empty**: write `K`. Brackets are for a term whose
  presence is decided by something other than its own value (a flag: `[W]` under `sum_over_samples`; a boundary:
  `[(r[0],)]`).

## Follow-up on example 3, and examples 4 and 5 (the zipper; `tv_retract`)

- **Jets are forgetful**: a jet is a local Taylor series, and it does not remember which function it came from.
  No mark for an "exact" jet operand in a contraction string (the maintainer; he asked to be told if conventions
  differ: the standard definition agrees with him). Where the library does treat a short jet as exact, that is the
  input: `P_in_i`, and the jet-size column `'leaf'` of the engine's table. So the distinction is already in the
  types, and `jet_contract` standing alone keeps its documented caveat (open finding 24).
- **Ragged or uniform is a tag on the type.** A supercore on the uniform layer is one contiguous array; a sequence
  of arrays that happen to have equal shapes is ragged. With the tag, the `len=d, elm_shape=` spelling describes a
  per-site object in both forms. Mixed forms in one call are not a third case: the kernel path that passes the
  zipper a tuple and a supercore (`ut3_linalg.py:465` into `_inner_product_frame_transpose`, 45 calls in eight
  test files) is a finding to repair.
- **A private scan body may keep a `'...'` einsum** when its only caller has parsed the operands ("I don't like
  ...'s if they can be avoided, but this one is not worth changing").
- **`rG` is written out** where it occurs (`rL` up to bond `d-1`, `rR` at bond `d`); no derived families in the
  vocabulary ("a weird one").
- Applied without objection: an extra leading stack on one operand is written with two named groups (`K+C`
  against `C`), solved, not guessed; a one-off condition between a boundary alternative and two other arguments
  (`None` or a vector needs `rA[0] = rB[0]`) is a note and one line on the parse result; one call with the three
  named patterns `FRAME`, `CENTERS`, `COORDINATES` opens `tv_retract`, and `_tangent_stack_split` goes.

## Tags (from examples 6 and 7; the maintainer's idea, 2026-12-14)

- **`P_in` is dropped as a space.** Nothing uses it (65 comments, no code). Input jets are `P⊗V_i` on their own box
  `F_in[i]`; the vocabulary says once that a jet axis shorter than the box is zero beyond.
- **Open or closed is type information of the call**, "another kind of type information": each end of a chain is
  open or closed in one call, set by whether `left_boundary` (`right_boundary`) is `None`, and read by every
  bracketed leg in the signature, inputs and returns alike. Agreed ("I like the idea of tags to deal with this kind
  of distinction").
- **Tag is one concept** for three things: ragged or uniform (set by the container), an end being open (set by a
  boundary argument), a flag-driven term (set by a boolean). A bracketed term has a guard; a bracketed leg takes its
  end's tag with nothing extra written; any other bracketed term writes its guard (`[W if not sum_over_samples]`).
  The matcher evaluates tags first, then every pattern is plain.
- **`left_boundary` and `right_boundary` are the entire left and right environments**, not things that close one
  particular T3 or tangent, and there are to be no separate `left_*` arguments such as a `left_mu` ("We were already
  leaning towards this anyways"). The tag asks only whether an environment was supplied; what the environment is
  belongs to the argument's pattern, which differs by family and can grow from a vector to a record.
- Still open from that batch: whether a boundary vector must be one of the listed forms (`_over_stack` accepts any
  trailing part of the stack); whether `probe_data_metric` keeps `W+K+C` in its comment although it cannot tell them
  apart.

## Examples 8, 9, 10 (`tv_probe_transpose`; `t3_to_ut3`; `fv_require_legs_open_or_size_one`)

- **Tags are per leg, set by the end's environment** (the refinement was put to him with the environment answer;
  not objected to). Today `None` opens the own leg and closes the far one with zero: a small table in the vocabulary.
- **`tv_probe_transpose` as sketched "looks good"**: the legs on the input `c` decided by the boundary tags before
  matching; `[W if not sum_over_samples]` on the return; `K` solved at the seam; the refusal names `c`.
- **The frontend parses too** ("I'd prefer to parse the frontend too, to help the frontend user"). A frontend
  method that delegates opens with its own parse under its own name; the backend function parses again. The
  parameters that only carry a caller's name into a backend message can then go.
- **Uniform patterns: agreed** ("Yes, I think this is right"). A uniform object's pattern is its ragged twin's with
  the tag `uniform`; the family letters mean true sizes; an array axis written with a family is padded, at least
  every member; the parse returns the pads under their own keys and the true mode sizes from the `shape` tuple;
  true ranks stay in the masks. This settles decision 3. **A watch item:** "the padding is tricky and I can imagine
  possible traps. So if this starts to lead to complications during the implementation we should revisit it rather
  than barreling on."
- **"Open or of size 1" is not added to the language.** The matcher part of `fv_require_legs_open_or_size_one`, and
  maybe the whole function, is hoisted one level up into its callers; whether a small function for the precondition
  and its wording remains is under discussion.
- Not answered, taken as Claude's recommendation until he says otherwise: a boundary vector must be one of the
  forms its comment lists; `probe_data_metric` keeps `W+K+C` in its comment.

## Closing the workshop (2026-12-14)

- **Thinning or removing helpers by hoisting their matcher functionality one level up is a general principle of
  the arc**, within reason. "If helper functions start becoming unnecessary and disappearing, that is a sign that
  things are going well."
- One small function for the precondition "closed and wider than 1 is refused" (taking plain values from the
  caller's parse, with the reason as words) replaces `fv_require_legs_open_or_size_one` and
  `tt_require_open_or_size_one`. Proposed by Claude as a small call; not objected to ("Excellent").
- **A boundary vector must be one of the forms its comment lists**: "fine for now"; it may be adjusted when the
  graded boundary messages are designed.
- **`probe_data_metric` keeps `W+K+C`** in its comment.
- "I think we are aligned and you understand my intentions." Next: the plan document (`../PLAN.md`) and a brief.

## Approval (2026-12-14)

"Your 6 calls are good, and I approve the plan." The six: the names `match_types`, "type pattern" and
`backend/base/type_patterns.py`; the parse returns a frozen record of plain mappings; Part A before Part B; a slice
is a backend family with its frontend classes; the laws stage starts as a spike with a fallback; "uniform" or
"packed" as words is left to check-in 1. Implementation starts after the conversation is compacted; where the arc
stands is `../STATUS.md`.

## Check-in 1, after stage A1 (2026-12-14)

The page was `../checkin1_2026-12-14.html`. "Good work so far." His answers:

| # | Question | Answer | Firmness |
|---|---|---|---|
| 1 | one word or two for the form | "One word: uniform." `packed` is not a word of the language; the class `PackedVectors` keeps its name | firm |
| 2 | where the tags sit when an argument may also be `None` | "Move the tags into the alternative they describe": `None \| ragged or uniform, len=d, elm_shape=...` | a lean |
| 3 | keep the table for a frame's far legs | "Revisit in graded boundary messages. For now your call." Claude's call: drop it; a bracketed leg is present when its end is open. It comes back, if needed, with the graded boundary messages | Claude's call, to revisit |
| 4 | any name to change | "Keep them." | firm |
| 5 | the language's page `docs/type_patterns.md` | "read quite well. I had no problems following it." | |

Not objected to: the choices A to I of that page (the module names, `TypePattern` with `type_pattern` and
`tuple_pattern`, `UNIFORM_*`, `s[name]` reading sizes and tags, flags through `given`, jet blocks sharing a number
of axes, `SyntaxError` for the calling function's mistakes, the order hint, `shape=` in messages), and carrying on
into A2 without waiting.

## Check-in 2, after Part A (2026-12-15)

The page was `../checkin2_2026-12-15.html`. His answers:

| # | Question | Answer |
|---|---|---|
| 1 | when today's code accepts something its comment never promised: keep or refuse by default | No default. "This seems like something that has to be judged on a case by case basis, based on an assessment of the intended meaning of each function in question." He asked for concrete examples and where such cases show up; they were given in the conversation (see below) |
| 2 | the two examples that use a residual as an element of `Y` with no data metric | "Yes, change them." (B6) |
| 3 | may a comment name a declared pattern in place of spelling it out | "No, spell it out as planned." The ruling of 2026-12-03 stands: a frame is spelled out in every signature that takes one |
| 4 | where test mode runs | "CI leg." Built with the first converted slice: the suite under test mode against a committed list of findings |
| 5 | how often to report in Part B | Claude's recommendation: a short written report per slice, one check-in after B3, otherwise only the plan's stop rules |

**How question 1 is carried out in Part B** (Claude's reading of his answer; put to him in the conversation): for
each function converted, the implementer states in a line what the function computes, and every input accepted
today beyond what the comment says is put in one of three classes. (i) The function's mathematics has it (a value
that is the same for every element of a stack; an operand with an extra leading stack; `None` and the defaults):
it is written into the pattern, as an alternative, as two named stacks, or with `~`. (ii) It is a looser container
for the same value (a list for a tuple, nested lists for an integer array where the comment already says so): it
stays accepted. (iii) No meaning can be given to it: it is listed in the slice's report and decided by the
maintainer before it is refused. Nothing that works today is refused on a default.

Checked by running on 2026-12-15, correcting two cases listed earlier as "accepted today": tangents with
`K = (1,)` and `K = (3,)` are already refused by the frontend (`+`, `inner`); an entries index with a Python
integer among array members is already refused. Accepted today: `damped_pseudo_inverse` with a scalar `eps` on a
stacked matrix (comment: `shape=C`); `t3_absorb_weights` with weights of no stack on a stacked T3; an entries
index as nested lists (its comment says so); input jets with more leading axes (they are the sample stack `W`).

## Check-in 3, after stage B3 (2026-12-15): first answers

The page was `../checkin3_2026-12-15.html`. He was still reading it; these came first.

| # | Question | Answer |
|---|---|---|
| 1 | continue Part B although it is past its estimate | "Yes, continue. The costs are acceptable. Use the reviewer as you see fit." |
| 2 | parts of one object with different stacks | Probably never intended: "For things like a T3, its cores should all have the same stack C; if some cores have a different stack, then it is an error." Different stacks on different objects in one function are common (a T3 at `C`, probing vectors at `W`). The place he sees room for confusion: backend functions on tangents, whose frame has `C` and whose coordinates have `K+C`. **A short pause to think through a handful of examples together before B4.** |
| 3 | a damping with more axes than the matrices' stack | "Yes, keep refusing." |
| 4 | may `xcat` refuse strings | Not ruled: due diligence first. `xcat` exists to concatenate arrays with the numpy or jax dispatch; strings are not traced data and can be joined with numpy. Checked the same day: `xcat` has four call sites, all in `t3_orthogonalization.py`, all joining tuples of cores or supercores; `xappend` and `xprepend` are never given a string either. Put back to him with that |
| 5 | may `x + ux` and `x * ux` refuse | Yes, and as a principle: **in a polymorphic function ragged works with ragged and uniform with uniform; mixed is an error whose message tells the user how to convert between the two.** Mixing was supported in some places in the past and is not intended any more |
| 6 | may `t3_from_vector` refuse a vector of the wrong length | "Yes, definitely." |
| 7 | unstacked weights on a stacked uniform T3 | A lean: no. "Everything in uniform is supposed to be stacked." To check: whether the user has the tools to do the stacking. Checked: `T3Weights.stack` (a tree of weights into stacked weights) and `UT3Weights.from_t3weights` exist, so it can be done in two steps; there is no tool that repeats one set of weights over a stack, and `UT3Weights` has no `stack` of its own. A note to consider adding one later |
| 8 | the sentence on exact sizes | The sentence is good; where it goes was unclear. It was proposed for `CLAUDE.md` at the repository root (titled "T3Toolbox — project guide"), at the end of the paragraph "To contract arrays, reach for `contractions.contract`" under "Batch axes". Put back to him |

## Check-in 3, continued (2026-12-15): stacks within one object

- **The rule, agreed ("The rule makes sense to me"):** within one object every part carries the object's stacks,
  with exactly the same sizes; where an object has a part with an extra leading stack by design (a tangent's
  coordinates at `K+C` over its frame at `C`; uniform masks at `C` beside coordinates at `K+C`), the pattern names
  both and the common part agrees exactly; a stack of size 1 never stands for a larger one inside an object.
- **His one caveat: the weights for fitting.** The intended end state supports either weights broadcast over the
  modes (the normal case, built by scaling and equalization) or full weights over the modes (fine control:
  individual scaling of components in each mode's space). He does not think there is a use for mixing the two but
  is not certain, and asked for a look at how weights are handled for fitting. An agent was sent to survey it
  (read only); its answer goes to him before B6 writes those patterns.
- **`fv_to_t3` (one term of a tangent as a T3):** "promote all cores to have stacks K+C and make the result an
  honest-to-goodness T3 with stack K+C." The cost is memory, about 2x, and extracting one term of a stacked
  tangent is not performance critical; a user with such a need can build the mixed object themselves. So
  `t3_to_dense` requires one stack like every other T3 function. Done in B4.
- **`xcat` may refuse strings.**
- **The sentence on exact sizes does not go in `CLAUDE.md`** ("I would prefer not to bloat the project's
  CLAUDE.md with minutia like this"): its home is a page a developer reaches for when writing a contraction. It
  is already there: `docs/grouped_contractions.md`, the subsection "Sizes are exact", which the project guide's
  table "When you work on..." points to for contracting arrays.

## The weights for fitting, settled for this arc (2026-12-15)

The survey is `../weights_survey_2026-12-15.md`. Two weights multiply in fitting: a block weight (one number per
block, exact shape, what the library's scaling and equalization build) and a full weight (shaped like `z`).

- **"Yes, keep ~W and ~C on the full weight, with the mode-space axis exact."** The pattern is as
  `sampling_types.py` has it.
- **One pattern of 1s across the `d` arrays of a probe full weight:** keep the requirement where packing needs
  it, stated there as a limitation, and not part of the type.
- "We may revisit these items in a later arc; full weights keep coming up as a sticking point. This is beyond the
  scope of the matcher arc." So B6 writes the patterns and corrects the comments; it does not redesign weights.

## The rulings of check-in 3 as applied

- Ragged with uniform is refused, `/` included; `docs/howdoi/checking.md` caught the old exception type and was
  edited with his permission.
- **`t3_scale` with one scale per stack element** (`s` of shape `C+(1, 1)`) works and is right, undocumented. An
  implementer had narrowed `s` to a number; that was undone. It stays accepted and unparsed.

## Were the two undone narrowings over-reaches? (2026-12-15, open; to discuss at the next convenience)

He questions the undoing, not the narrowing. In his words: "xcat is a low level helper function, so it's use can be
fairly judged by use within the library (this is the case for everything in common.py). If no library
functionality uses xcat to join cores of different axes, we can safely disallow it." And the larger point:
"Historically we have been overly broad in what functions we make public, which is making these decisions more
difficult. At the next convenience, let's pause and think about this. Maybe we can close up some of the functions
that are not intended for the user."

- `xcat`'s four call sites (all in `t3_orthogonalization.py`) join Tucker cores with Tucker cores and TT cores with
  TT cores. So by his test it may refuse arrays with different numbers of axes. Not changed yet.
- B4a runs under the cautious instruction (an input that works and has a meaning is not refused); its lists are read
  again once the question of what is public is settled.

### What should be public, continued (2026-12-15; being discussed, nothing changed)

- **No simple metric.** "I want to be very very careful to not let simple metric like 'used in an example' or
  'computes something with the library's objects' become the test for whether something should be part of the API
  surface. I expect this would exclude a huge amount of things which are useful to users." His example:
  `truncated_svd` is useful to users and stays user-facing.
- **The split he sees:** "computes something mathematical" against "is plumbing", a hard line, since broadly
  construed almost anything is mathematical ("after all, concatenation is a mathematical operation").
  `tt_boundary_is_open` and `require_open_or_size_one` seem internal to him; `tt_boundary_vector` is harder to say
  (a user closing a boundary has one case, and most of the function is validation, done at the seam anyway).
- Of the 90 backend functions that neither the user docs nor the frontend name (the engine's steps aside), reading
  each one's purpose puts about 22 as plumbing; most of the rest are mathematics.

**Settled (2026-12-15): three classes, not two.**

1. **Mathematics**: public. An input is judged by what it means.
2. **Tools for our conventions, where a user meets them**: public, and "arguably the most important tools for the user,
   since they can't lean on the mathematical meaning to figure out what to do." His examples: the `check_*` functions
   of `packing.py`; `partition_static`, `rebuild_static`. An input is judged by what a user could bring to it.
3. **Plumbing**: serves our conventions where a user never meets them. An input is judged by what the library passes.

"I agree with all of the plumbing calls in the table": in `common.py` `xcat`, `xappend`, `xprepend`, `ragged_scan`,
`numpy_scan`, `ragged_map`, `numpy_map`, `items_are_uniform`, `readonly_mask_copies`, `require_pads_cover`;
`tt_boundary_is_open`, `tt_boundary_vector`, `ut3_boundary_vector`; `require_open_or_size_one`,
`tt_require_open_or_size_one`, `require_left_orthogonality_kept`, `require_unstacked_for_regularizer`;
`normalize_max_ranks`, `tree_depth`, `get_first_leaf`, `trees_have_same_structure`, `tree_depth_of_tree_over_leaf`.
The sharing-label converters were in doubt and stay public. Read one function at a time; in doubt, public. Still to
settle: how plumbing is marked.

**Marking plumbing, settled (2026-12-15):** "Agreed; leave those functions out of `__all__`", and say so in the module's
docstring, as `sampling_steps.py` does.

**`t3_scale`, settled (2026-12-15).** "The user can pass a single scalar number, in which case all tensors in the stack
are scaled by that number, or it can take a stack of scalars of the same shape as the tensor stack, C, in which case
each tensor in the tensor stack is scaled by the corresponding scalar." So `s: shape=() | shape=C`; the accidental
`s[:, None, None]` form goes. This is a bug today, not only a comment: run on 2026-12-15, `t3_scale`,
`t3_plus_scalar` and `ut3_scale` given `s` of shape `C` raise numpy's error, or, where the stack's size equals the last
mode's size (the padded one on the uniform layer), **return a wrong tensor with no error** (`s` lands on the mode axis).
To do after B4a is committed, for all three, with a test where the two sizes are equal. **The
frontend's `x * s` and `x + s` take it too** ("Yes, allow it as recommended"). The identity with the dense tensor aligns
`s` with the stack axes, `s[..., None, ..., None] * x.to_dense()`, not with numpy's last axes: the docstring says so.

**"An object is given whole", after B4a (2026-12-15).** "I see the value here and I'm ok with the broad idea", with two
points: if it meant functions now taking a piece must take the whole object, that changes signatures, "probably a good
trade, but we need to be aware that we are making it"; and "there are some circumstances where a piece of an object
makes sense independently" (the TT cores of a T3 are their own unit, and a TT operation should not require Tucker
cores). As carried out: no signature changes in this arc; the rule is about an argument that already is an object.
Checked on the same day over the public functions of `backend/algebra`, by parameter names: functions on T3s, frames and
tangents take the object whole, chain functions take the TT cores alone; the one library call found with an empty
half is `manifold.py:735`, `t3_sharing_residual((tucker, ()), ...)`. Asked: should that function take the Tucker
factors alone. Not checked: the sampling and optimization folders, and the frontend.

**Settled: the sharing residual takes the Tucker factors alone (2026-12-15).** "Yes, this is probably right. Although we
do not support it, this could be useful independently for tying tucker factors when a different type of tensor
network is in the center instead of a tt": a plain Tucker decomposition with shared factors, or a tree Tucker network
whose outermost cores are basis matrices that may be shared. No plan to support these soon; "the conceptual existence
of such extensions argues for treating it this way." For `t3_sharing_residual`, `t3_tucker_factors_shared` and their
uniform twins; done in B4d (the twins may wait for B5). **The tying function
too** ("Yes, good idea"): `t3_tie_tucker_factors` takes the factors and returns the tied factors. **And the names
change with the signatures** ("Yes, please rename as recommended"), after `tucker_change_core_shapes`:
`t3_sharing_residual` to `tucker_sharing_residual` (the name he was shown); following it, `t3_tucker_factors_shared` to
`tucker_factors_shared` and `t3_tie_tucker_factors` to `tucker_tie_factors` (told to him in the same conversation). The
uniform twins' names are proposed to him when they change.

**The annotations must not get weaker (2026-12-15).** He noticed in the code that frames had become
`typ.Tuple[typ.Sequence[NDArray], ...]` where four sequences were spelled out before. "The additions of this matcher arc
should strictly strengthen the existing typing, not weaken it." Measured against the code before the arc: 21
annotations had lost their fixed number of parts, 19 of them in B4a. Now principle P16 of the plan; repaired, with a
static check of annotations against comments.

## The type information in the annotation itself? (2026-12-15, the maintainer's idea; under discussion)

He wonders "whether the signature comment is the appropriate place to carry the implicit type information", and
proposes `typ.Annotated[NDArray, ...]`: the source of truth in the code and not in comments; "the change would be largely
mechanical, and probably a strict improvement". Open for him: whether ragged or uniform belongs to the language or is a
constrained TypeVar. He asked whether to pause the arc and talk now, or to finish the arc and plan this after.

A throwaway prototype (`../annotated_trial_2026-12-15/`: `proto.py` runs, `typed.py` is for mypy), on today's parser:

- `typ.Annotated` exists from Python 3.9, our floor; the prototype runs on 3.9 and 3.11.
- `t3_zeros`, `tv_to_dense` with its boundary, a T3 in either form and a uniform T3's whole `.data` (which a signature
  comment cannot state today) are parsed from the annotations alone, with the same results and refusals as today.
- The Python type carries the container: `None` and `'ones'`, the number of parts, and ragged or uniform (a `Sequence`,
  an array, or the TypeVar) need no words in the pattern.
- mypy sees through it: a frame of three stores, a wrong string and a mixed call are errors.
- Seen: the names of the parts (down, up, left, right) go missing from messages unless the pattern carries them; a short
  alias for `typ.Annotated` hides it from mypy. Not tried: how the API reference and an IDE show it.

**Decided the same day, on the idea of `typ.Annotated`:** the order works for him (finish B4c; hold B4d; signatures written
out side by side; one file as a trial; then the converted functions by script with each pattern checked identical; then
B4d to B8 in the new form). Ragged or uniform in the Python type "seems preferrable"; his concern, that the parser
deduces it again and that functions need to know it, is met by keeping the form an output of the parser
(`s['form']`), as it is today. On density: newlines and white space make it readable "even though the table structure
is lost". The comparison page is `../annotated_trial_2026-12-15/signatures_2026-12-15.html` (six functions, each run on
Python 3.9 and 3.11), with four questions: the layout (every piece on its own line, or one part of an object per line);
how a body asks for its parse; whether a signature may name a whole object; the trial file. Found while writing it:
`RaggedOrUniform` should take tuples, as `RaggedOrPacked` does, not any sequence, or results lose their tuple type.

**His answers on the page (2026-12-15).** (1) "Oh! Option B reads extremely well to me. Better than the original." (2)
"Using locals() is clean"; the parser looks only at parameters whose annotation carries a pattern. (3) "I like to keep
spelling it out. Constrained typevars force an exception to this and are a known limitation." (4) "tv_operations.py is
a good trial." The design as it is to be built: `../ANNOTATED_DESIGN.md`.

**The pattern's form, settled the same day.** An object with named fields and not one string ("I think a newcomer to the
library will understand this better. The length is an accepted limitation."); the name `Spec` ("Spec is good"); full
names without the `typ.` prefix, `Annotated[Sequence[NDArray], Spec(...)]`, and no abbreviations.

## The trial is read: ADOPTED for the whole library (2026-12-15, evening)

"This is really excellent. With this format, I can see and understand the types of a function at a glance." "Yes, this is
design pattern is excellent and I want it on the whole library. I will probably start using this pattern
(language+parser+typ.Annotated) to handle other thorny typing situations I encounter in the future in other projects."

**1. How long lines are split.** At the initial bracket first, with the closing bracket on a new line ("I understand that
for AIs these extra lines make it harder to understand, but for me as a human, it helps"). In his words and code:

        left_boundary:   Union[
            None, Literal['ones'], Annotated[NDArray, Spec(shape='(rL[0],) | C+(rL[0],) | K+C+(rL[0],)')]
        ] = 'ones',

  "And if it becomes really long, this allows further newlines at natural places":

        left_boundary:   Union[
            None,
            Literal['ones'],
            Annotated[NDArray, Spec(shape='(rL[0],) | C+(rL[0],) | K+C+(rL[0],)')]
        ] = 'ones',

  And a part that is too long:

            Annotated[
                Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')
            ],

  or, longer still:

            Annotated[
                Sequence[NDArray],
                Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')
            ],

**2. Boundaries: the union with `None` and `'ones'` "feels somewhat awkward".** If open (`None`) were the default, a user
would pass an array of ones and much would resolve; minimalism argues that open is the most natural. "But in practice
open boundaries are the weird case, and ones are the common case, so we need to keep ones as the default. It seems like
there must be a better way to handle it. I don't know. If you have any good ideas, I'd like to hear them. But if nothing
immediately comes to mind we can go with it how it is for the remainder of the matcher arc and revisit the issue in the
graded boundary messages arc."

**3. The docs.** The type information goes into the docstring, "e.g., under a 'Parameters' heading", checked by program
against the annotations: "the type annotations are the source of truth and drift between the docstring and the
annotations is caught immediately. In this case it will no longer be useful to also render the signature in the docs; our
main purpose for doing it now is to show the type comments."

**4. Notes stay out of the `Spec`.** "It is not really type information. Or if it is type information, it is not part of
the language and should be handled elsewhere; putting it in the spec makes two sources of truth. I would lean towards
putting it in a trailing comment or in a docstring." So the field `note` goes.

**5. Long names of returned parts:** "I'm ambivalent on the long names. Your call." (Claude's call: shorten.)

Next, as put to him before: how a signature states an object whose arrays are inside it (`self.data`, `x.data`: 44
functions), with examples, before a script converts the rest and before B4d.

## Objects, boundaries, the docs: his answers (2026-12-15, after compacting)

**1. Objects: yes** ("I am happy with A to D. This is what I was envisioning as well."):
- **A.** A class states its types once, on its fields: `tucker_cores: Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='C+(n[i], N[i])')]`.
- **B.** `self` carries nothing: the parser reads its class, so `n`, `N`, `r`, `C` in a method's signature are those of `self`.
- **C.** A bare class name means the class's own letters: `other: 'T3Tangent'` has the ranks, modes and stacks of `self`.
- **D.** An object whose letters differ has them spelled out beside the class name, one `Spec` for each field:

        other: Union[
            Annotated[
                'TuckerTensorTrain',
                Spec(name='tucker_cores', len='d', elm_shape='C+(nB[i], N[i])'),
                Spec(name='tt_cores',     len='d', elm_shape='C+(rB[i], nB[i], rB[i+1])')
            ],
            Annotated[NDArray, Spec(shape='C+[(r[0],)]+(N[0],...,N[d-1])+[(r[d],)]')]
        ],

  (Not a renaming `Spec(letters='n=nB, r=rB')`: a second notation.) A prototype on the trial branch: A and D give the
  same pattern objects as `T3` and `T3.renamed(...)`; the language already reads "an object or an array"; the parser
  has to learn to read a class.

**2. Boundaries: left as they are.** "We will address them more thoroughly in the graded boundary messages arc."

**3. The docs: the build writes the shapes** into the parameter list, from the annotations; the docstring holds words
only. **Tentative**: "Let's try the build for now and see how it goes for the rest of this arc. We may change this
later." The cost named to him: `help()` does not show the shapes neatly.

**The rename and the go-ahead (2026-12-15).** `RaggedOrPacked` becomes `RaggedOrUniform` ("Yes, rename"). Go-ahead for: the
trial merged into `matcher-arc`, its copy and branch deleted (done); `tv_operations.py` and `tucker_tensor_train.py` in
final form, for him to read before the script converts the rest. "We are very far away from merging into main even after
this arc completes; graded messages still contains much work to be done."
Left for B6: `packing.form_of` returns the word `'packed'` (29 uses of the string in the library).

## His first look at `tucker_tensor_train.py` in the new form (2026-12-15, night): "Overall looking good"

**1. Types still unstated.** "Some functions like get_minimal_ranks have some implicit type information which could be
helpful to annotate. In this case, the tucker ranks have len=d, and the tt ranks have len d+1. There were at least a couple
like this. Perhaps a more thorough vetting of the annotations is intended for a later pass". (Claude's call: no later
pass; a file states all it can when it is converted.)

**2. `sharing = tuple(sharing)` before the matcher**: "I assume this is intentional? Just want to double check since it
changes locals." (It was: the parser refused an array of labels. The parser is to accept it, and the call to come first.)

**3. Line splitting, restated; this replaces the stricter reading of his earlier examples.** "The idea is that we try to
keep things on the same line as much as possible. And then only if we cannot, break out a little block with line breaks.
Within that block we try to keep things on one line as much as possible. Basically, the more things are on one line, the more
easy it is for me to read things as a table. But once a line gets too long we are forced to break it, and so we break it
cleanly into a new block. Also, the annotations before a break do not need to be aligned with each other." "Maybe think of
it like this: a vertically contiguous table-like aligned block is a big win, so take it when you can get it. If you can't get
it, don't try to align over a broken block." His example, the width being "a judgement call" (the `ww` line, 119 characters,
"looks ok"; the two boundaries on one line, 135, "are a bit long"):

        def apply(
                self,
                ww: Annotated[Sequence[NDArray], Spec(space='P⊗V_i', len='d', elm_shape='F_in[i]+W+(N[i],)')], # input jets

                order: Tuple[int, ...] = (), # the jet shape; F=tuple(n+1 for n in order)

                left_boundary: Union[
                    None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],) | W+C+(r[0],)')]
                ] = 'ones',
                right_boundary: Union[
                    None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],) | W+C+(r[d],)')]
                ] = 'ones',
        ) -> Annotated[NDArray, Spec(name='z', space='P', shape='F+W+C+[(r[0],)]+[(r[d],)]')]:

## While skimming `tucker_tensor_train.py` (2026-12-16, morning)

**1. Objects that go in and come out should say their shapes and ranks too.** Annotating the frontend class "is not strictly
necessary from a safety point of view, but it could be useful as a means of communicating to the user of the code what
constraints their inputs need to satisfy, and what the function ensures": that in `concatenate` the first rank of the next
matches the last of the one before; that in addition "the ranks add, and that the boundary ranks of the result are not
squashed". "It also serves as a contract defining the function going forward, so changes to the backend don't silently update
the frontend." His example: `unscale_modes`' trailing comment, "the same structure", "is the sort of thing that the annotations
are made for". He asks whether it is easy; "if it is difficult then we will have to weigh it".
  - Tried (2026-12-16): the result of `x + y`, with new letters for its ranks, fits; "the same structure" holds for
    `unscale_modes`, `x * 2`, `-x` and is found false for `x + y` and `reverse`. A rank that is a sum cannot be written: the
    language has no arithmetic. Proposed to him: (a) a bare class name in a return means the class's letters, as in a parameter
    (this would reverse the orchestrator's call of the night); (b) anything else is written out; (c) `+` and `*` between sizes,
    in returns only. The suite's test mode checks returns.

**2. One source of truth for a class's types.** `validate` reads `T3.body.patterns` while the methods read the class slots. "My lean
is to make the class slot annotations the source of truth for the frontend and use it throughout, e.g., in validate, and keep
the T3.body.patterns as the source of truth for the backend."

**3.** He needs his computer from 10:00 (Central) on 2026-12-16: pause before that.
**Go-ahead for A (2026-12-16): "Yes, go ahead with the steps in A": one rule for class names in returns and parameters; the rest written out; sums and products of sizes in returns only. B (validate reads the class slots) agreed with his lean.**

## After reading the night's transcript (2026-12-16, about 9:00)

- **`sharing` as a set or a generator: refusing is fine.** "The natural definition of tied modes is as a collection of disjoint subsets
  of 1,...,d, each subset specifying a group of modes which share a single Tucker factor." "If there is uncertainty we can be strict
  in what we accept, and it is the caller's responsibility to satisfy our contract." (A general leaning, worth remembering when an
  odd container is judged.)
- **The project guide's section: yes to putting it in `CLAUDE.md`**, "because it is something that will be useful for any agent working on
  the code", and "looks pretty good overall". Asked: an example with a return annotation, "since this will serve as the guiding light
  for all agents going forward"; "Spelled out, every time" must not read as outlawing an annotated class. "After this goes in, we
  should make sure to sweep the documents and make sure that stale guidance is removed" (`signature_style.md` and others). Revised in
  `GUIDE_SECTION_PROPOSAL.md`.
- **`squash_tails` annotates its return**: the ranks are the same but for the ones squashed, which become 1.
- **`LiftFactors`: a second look in the uniform stage.** "The fact that there is a difference in form between ragged and uniform is a code
  smell. Can the format be unified without making the structure too awkward?" And `SharedFrameData` with it.
- **`reading_signatures.md`: good**; its part on the old comment style goes when the whole library is converted.
- **The two how-do-I pages: update them** (done).
- **`+` on tangents at 45 microseconds is fine.** "If the costs get out of control, we may need to consider more detailed fixes."

**The section goes into `CLAUDE.md`: "Yes, please put the revised section into CLAUDE.md. Then update the handoff, commit and push, and we
will pause."** (2026-12-16; done.)

## Back after two days (2026-12-18)

- **Uniform objects in the backend stay spelled out**: "Please spell it out in the backend. This is helpful to me." (No class for the raw
  uniform tuple. B5b and B5c go ahead as B5a did.)
- **Masks as jax arrays outside `jit`**: he is neither for nor against, and asks for the reasoning; he recalls the design chose numpy, one
  reason being that `grad` should not differentiate with respect to a mask. Put to him: go back to requiring numpy (the design, the
  docs page and the two tests that were changed all said so; the only reason for the looser check was that it ran before).
- **Masks are numpy arrays, outside `jit` too**: "Yes, make masks strict again." (2026-12-18; done: a concrete jax array where `HOST` is
  written is a `TypeError`, a traced one too, with the message that says to close over it.)
- Long test runs are free again. An external drive, `/media/nick/Expansion` (1.9 TB), may be used for space.

## 2026-12-18, later

- **`T3Frame.random_orthogonal_like`: "Not a bug; update the docstring. Intended ranks are whatever the algorithm outputs."** He asked whether the
  resulting ranks are minimal in the sense of `t3svd` or simply reduced. Checked on 400 random frames: they are exactly
  `compute_orthogonal_representation_ranks` (legs open) of the frame's mode sizes, down ranks and tensor TT ranks; a base point's frame keeps its
  ranks (200 of 200); for other frames they are reduced and in a third of the cases not minimal. The docstring says so.
- **`typing.overload` for `+`, `-`, `*`: "Yes, good idea. Please use overload."** One stub for each kind of `other`, each with its exact ranks.
- **Bitwise equivalence is not required of numerical code**: "Small differences due to floating point rounding are acceptable as long as the new
  algorithm remains roughly as numerically stable as the old one." (For a change that only moves types into annotations nothing should move at all,
  so comparing bits is still the cheap check there; for a change of an algorithm or a form, compare to rounding and look at stability.)
- **`t3m` and the boundary legs**: "Leave the t3m boundary issue for graded boundary messages." Noted in `dev/graded_boundary_messages/README.md`.
- **Uniform `+` and `-` on tangents keep their parse** ("Leave the parse in + and -"), though eager `v + w` went from 17 to 50 microseconds; nothing under `jit`.
- **`MANIFOLD.transport` on uniform frames padded to different widths: "Yes, please fix it now."**
- **`packing.form_of` returns `'uniform'`: "Yes, please use 'uniform' here. Make a note after this arc to think about the terminology packed vs
  uniform more; maybe we can unify it at that time."** (Noted in `dev/HANDOFF.md`, "What is next", item 7.)
- **The masks of a stacked uniform corewise vector**: undecided. "On one hand, the uniform vectors are not necessarily associated with a given uniform
  T3, and this suggests not including the C stack. On the other hand, the masks of the uniform vectors have to match the masks of the uniform T3 when
  both are used together, otherwise the objects are not interoperable." He asked how the other cases handle it; the summary went to him in the
  conversation (a tangent holds its frame and has two stackings, over `K` and over `C`; a corewise vector holds a copy of the point's masks and has
  one `stack`, which stacks the masks too).
- **The stacks of a corewise vector: "Note it for later."** His model (the point carries `C`, the perturbations `K+C`), where the present form
  came from, and a sketch are in `dev/simplification/README.md`, "The stacks of a corewise vector". The seven written-out signatures stay.

## 2026-12-19

- **The dense reference: option (a).** "Go with option (a) to allow Spec in the reference and use annotations there." The guard allows exactly
  `Spec`, in annotations only.
- He asked for an intended compaction of the conversation at 94% of its window; `STATUS.md` was rewritten for it.
- **An argument whose type depends on another argument** (the engine's `frame`, `sample`): "Argument dependent types are a code smell and
  typically mean that one piece of code is trying to bundle things which should be kept separate." Ragged against uniform is one function in
  two representations and needs no case (`len=d` serves both; the constrained type variable outside the parser). For manifold against
  corewise, after the finding that the corewise call is the call at the frame `(B, G, G, G)`: "Let's do C now and plan to look at B during
  graded boundary messages" (C: the entry reads the short form `(B, G)` as the frame it stands for, one set of types; B: the engine takes
  only a frame; noted in `dev/graded_boundary_messages/README.md`).
- **The optimizers are for least-squares fitting of T3s to sampling data**; a mini-arc after this one puts fitting below and the optimizers
  above and removes the oracle argument (`dev/OPEN_QUESTION_extension_surface.md`, top; `dev/fitting_and_optimization_layers_2026-12-19.html`).

## 2026-12-20, after the arc's report

- **Arrays are given as arrays.** "There is no intention to support representation of arrays as nested lists; quite the opposite, the caller
  should supply arrays essentially everywhere. The caveats are in the ragged layer, where each site may be provided as an array within a
  list ..., and during stacking and unstacking, where unstacked objects may be given as a tree like recursive sequence of sequences ... But our
  functions do not support operations on the tree like sequence of sequences; the user must either stack then call the desired function on
  the stack object, or call the function on each object within the tree separately. And this nesting does not extend down into the objects
  themselves." So: a matrix given as a nested list of floats is refused (`truncated_svd`, `down_svd_pair`; item B of the report), and refusing
  a core given as a nested list was right (item C).
- **His concern, to be looked into before anything else is built:** that the last stages kept behaviour that does not matter and built code
  for it. "Sometimes at the end of a long arc I have seen that agents get fixated on things that don't matter (holding themselves tightly to
  slightly mis-specified constraints, often self-imposed, rather than using judgement and thinking of the bigger picture) ... Are there any
  things built over the last part of the arc which were done just to match existing behavior, but don't make sense in the bigger picture? One
  of the points of the arc was to use judgement to decide what the mathematical definition of the functions is when it is unclear from the
  code, and annotate appropriately." An audit is under way (read-only).
- **His answers to the audit** (`AUDIT_kept_looseness_2026-12-20.html`), in his words: "1. Yes, a python number may stand where an array
  with no axes is due. (firm) 2. Keep the notes, stop pinning their wording to the tests (lean). 3. The proposal sounds right (\"an input
  outside the mathematical type is refused\"), but I would like to talk through some concrete examples before making a decision. 4. Yes. Do
  those now. And after the mini-arc, we will have a more detailed session where we look more carefully at the annotations and language and
  try to align things with the intended mathematics where there are differences; this will be back and forth discussion rather than
  independent work. Getting the annotations right is key because they serve as the definitions which all future work will build on."
  So: items A to F of the audit are removed now (`REMOVAL_BRIEF.md`); for G the notes stay and tests stop pinning their wording; the rule of
  check-in 2 stands until he has talked examples through; a session on the annotations follows the fitting mini-arc.

## 2026-12-20: concrete cases for the rule on inputs outside the stated type

He asked that in this discussion his earlier rulings not be used as constraints ("relying on my earlier rulings as hard constraints
defeats the purpose of what we are doing here"). Each case was argued from the mathematics. Decided so far:

- **Case 1, `aligned_padded_frame` with an old point on another stack**: the argument should not exist; it led to the padded start
  (`dev/PADDED_START_BRIEF.md`). A step before "refuse or accept": should the argument exist?
- **Case 2, `batch.take([0, 3])`**: refused. "it simplifies things ... and ... it is a relatively low-level function used mostly internally.
  For highly user-facing functions, we may consider allowing lists of indices in place of arrays; My gut says to disallow it even there, but
  I can't completely rule it out as a blanket rule; there may be exceptional edge cases." Reasons on the merits: a list carries no array
  library; under `jit` it is a container of separately traced scalars; its dtype is numpy's guess; a conversion at the door has to be at every
  door.
- **Case 3, containers**:
  - A collection of `d` arrays as a list or a tuple: fine (a list comprehension is how people make `d` arrays). Not a generator, not a set.
  - A record of fixed parts (`(tucker_cores, tt_cores)`, a frame's four stores) given as a list: **allowed**. "The very first thing a new
    user will try to do is create a TuckerTensorTrain with their list [tucker_cores, tt_cores], and this common operation is immediately
    rejected. It's an unexpected harsh introduction, and a frictional cost ... I think we have to allow lists for situations like this, even
    though I agree that a tuple is more natural when the number of elements is known."
  - Integer parameters (ranks, shape) as a list, a `range` or an integer array: fine. The criterion found: where the body uses the parsed
    value (`s['n']`, a tuple of integers whatever was passed), other representations are harmless; where the body uses the argument itself
    (arrays), the representation has to be exact.
  - Sharing labels: "Keep \"any hashable\""; "the user must provide a definite ordered sequence of hashable labels. Sets and generators are
    out." (`shared()` calls `tuple()` on anything today, so a set is stored in arbitrary order: to correct.) A string of labels is left as
    it falls out, without a rule.
- **Case 4, data shared by a stack of models** (`y` and the full weight with an axis of 1 on `C`, written `~C`; a `LocalModel` at a stack
  of base points): kept. "Let's keep it. My reasoning is that it is mathematically well-founded, and getting rid of it makes the code more
  complicated rather than less." His use: many fits computed, their quality compared. The criterion found for a capability with no present
  user: if it is the same code path as something supported and its meaning is fixed by the mathematics, it stays (removing it means adding
  a guard); if it needs code of its own, it waits for a need. An acceptance is fine when the type states it, with its meaning.
- **Case 5, the predicates (`*_weights_consistent`) and the checkers generally**: "Most of these are historical. Before the matcher, we left
  correctness checking out of most of the backend functions, because it was too complicated and would bloat the codebase. But we wanted to
  allow the user to do checks if they so desired. Hence these checker functions. Now with the matcher in place, these checking functions may
  no longer be necessary. So my lean is D [remove], but cautiously. If there is a checker whose functionality is subsumed by the matcher
  engine, we can remove it, and that is viewed as a win for the matcher arc. For cases where it is not totally clear (maybe the matcher does
  most of the work but there is a small piece it cannot do), we have to look at it case by case. My lean in these cases is to remove the
  checker and hoist the small remaining checks into the functions themselves. But this cannot be done as a blanket rule, judgement is needed
  based on the circumstances." An inventory of the structural checkers is being made for him to judge from, one by one.
- **The checkers, decided one by one** (the inventory found 4 weight predicates, 10 data checkers in `packing` with
  `LeastSquaresBatch.check`, `check_mode_scales`, and things that are not checkers: `validate_sharing` a converter, `frame_form` a reader,
  `check_given_base_point` numerical, `require_frame_structure` and `tt_require_open_or_size_one` checks already inside functions):
  - The ragged predicates `t3_weights_consistent`, `fv_weights_consistent` and their `is_consistent_with` methods: "Yes, remove." They are
    copies of the absorb functions' parse.
  - The uniform predicates carry a check the absorb functions lack (the weights' masks equal the object's: `ut3_absorb_weights` and
    `ufv_absorb_weights` return a wrong answer silently without it): hoist it into the two functions, the second gaining a masks argument,
    and remove the predicates. "Ok, but weakly and not precedent. The concern is forcing backend functions to become heavier (more
    arguments) just for the purpose of checking things. Here I guess it is ok. I don't want this to become a pattern applied blindly going
    forward."
  - `check_mode_scales`: the backend rescale functions state one scale per coordinate, `(N[i],)`, and parse it; the length-1 broadcast is
    refused; the checker goes. ("Yes.") The two regimes he named are two mechanisms: one scale per mode and jet order is a block weight;
    a scale per component of a mode is a mode rescaling (a change of coordinates, undone by `unscale_modes`) or a full weight.
  - A non-raising entry point of the parser: "Nothing now. The user can use your try/except recipe."
  - The data checkers of `packing`: to the fitting mini-arc, with the idea that the batch checks its own arrays when it is built, as the
    other frontend classes do.
- **Padded start, the points left open by its build**: `gradient_descent` gets a `g0norm=` keyword ("Yes"); the centers of a point at a new
  frame are computed by zero padding from the old centers (the backend's `fv_padded_centers`), not by projection, and the frontend form is
  a method of the base point named `at_padded_frame` ("Yes, use at_padded_frame").
- **Case 6, a precondition on boundary legs**: "Boundary conditions are only enforced where necessary. If a function needs legs of size one,
  we enforce it right there in that function, and we do not allow the requirement to creep outwards to other functions or classes. The
  question of whether to squash and proceed or raise is made on a case-by-case basis; we have not found a general rule. Previously we had a
  recurring problem where bugs were found in a function with requirements, and to fix it the agents started propagating the limitations
  outwards broader and broader, until things like boundary legs were not really supported any more, or were supported inconsistently."
- **Case 7, the uniform core direction in the lift's wider padding**: "the padded layout is part of the type (lean)." So the engine's entry
  should take one layout; how the uniform lift comes to produce a wider one, and the smallest change, is to be looked at (item H of the
  audit).

