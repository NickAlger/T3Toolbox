# T3Toolbox — project guide

A working reference for collaborating on this codebase.

This file states aims and the reasons for them. Where following a line here would make something
notably bigger or stranger, the line is being read past its purpose: say so.

## What this is

Pure-Python (NumPy + optional JAX) library for **Tucker tensor trains (T3)** — a Tucker
decomposition whose central core is stored as a tensor train.

- Repo: `github.com/NickAlger/T3Toolbox`. `main` is the released or release-ready library, and changes only by
  pull request. Work happens on a branch, pushed often: a push there is a backup, not an endorsement.
- Authors: Nick Alger, Blake Christierson.
- Env: pure-Python (numpy + optional jax), **forward-compatible across numpy 1.22↔2.x and
  jax 0.4.30↔0.10**. Run tests/scripts with the project's env Python and `PYTHONPATH=$PWD`; the optax
  example also needs `jax`+`optax` installed. 
  *(Local env paths + the `pip --only-binary` compiler workaround are maintainer-specific machine setup,
  not package requirements, so they live outside the repo.)*

## Where things live (routing rule)

**Durable knowledge goes in `docs/`; `/dev` holds what is alive while a thread is open**:

- **User-facing docs** → `docs/` 
  (rendered Sphinx).
- **Durable contributor references** → `docs/contributor/`
  (dev-facing but public and permanent).
- **Ephemeral working notes** (handoffs, status, plans) → `dev/`; dated superseded ones →
  `dev/archive/`. The living current-state/handoff is **`dev/HANDOFF.md`**.
- **Research experiments + findings** → separate research repos which import the library
  (maintainer-local).
- **Maintainer-personal preferences** (work style, commit signature, local env) → outside the repo.

**Handoff ritual:** when wrapping up, refresh `dev/HANDOFF.md`. 
Sweep superseded notes into `dev/archive/` as dated files.

## Architecture

### Aims

**The code follows the mathematics.** Each piece of code corresponds to something mathematical:
a class to a kind of object (a point, a frame, a tangent vector, a covector), so that a signature
says which spaces a function maps between; a function to a mathematical function; an interpreter's
strings or tables to a notation; a geometry to a manifold with its operations; an oracle to an
objective. How this is done differs by folder (see "Where code lives").

A reader who knows the mathematics should be able to match the code to it. Plain functions and
plain data serve that better than a software pattern the reader would first have to learn.

Three aims hold everywhere:

- **Mutable state is avoided** as far as is reasonable.
- **Functions are typed as far as possible**: Python's annotation for what it can express, a `Spec` beside it
  for what it cannot ("Types in signatures", below). This has drifted (`typ.Any`); an audit is planned.
- **The frontend is frozen dataclasses** that hold the arrays defining an object. A method unpacks
  `.data`, calls a backend function and re-wraps. The frontend does little itself.

Where the code falls short of its folder's aim, the aim is the guide, not the code. Repairing the
shortfall is work of its own: raise it, and leave it out of a change made for another purpose.

### Objects, tiers, preconditions, and limitations

**An object has few properties; a function has preconditions.** A class holds arrays and checks that
they fit together. Whatever else may be true of them (an orthonormal frame, gauged coordinates, tied
factors, minimal ranks, a boundary leg of size 1, an unstacked object) is a precondition of the functions 
that would be wrong without it, and is stated at the first function that strictly needs it. The aim is 
generality: a property built into an object is imposed on every function that takes the object, including 
those that never needed it, and is hard to take out again.

The library is built in tiers. Each tier adds mathematical structure, and its functions state the
preconditions that structure needs:

| Tier | Structure added | What its functions ask for | Examples |
|---|---|---|---|
| 0 | a network of arrays | shapes that fit | `to_dense`, `+`, `*`, sampling and its transposes, cut and join |
| 1 | linear spaces and their duals | the same frame; a vector or a covector | sums of tangents, the tensor of a tangent, the bare coordinate dot, corewise vectors |
| 2 | the metric | an orthonormal frame | `inner`, `riesz`, `gauged`, `pair`, the projections |
| 3 | the manifold | minimal ranks, as a caveat | the tangent space's dimension, a retraction that keeps the ranks, curvature |
| 4 | optimization | a tied start, conditioning, tolerances | the optimizers, fitting |

Tiers 0 and 1 are algebraic: what they do would make sense over any field. From tier 2 outward the
reasons are analytic: an inner product, then smoothness, then convergence. This sorts preconditions
by why a function needs them. How one is checked is a separate question ("Errors and checks"): the
precondition on boundary legs of the projections has an analytic reason and is checked from shapes; "the same frame"
has an algebraic reason and is checked from numbers. When placing new code, it helps to ask which
tier it belongs to, and to let it ask for no more than that tier needs.
(`docs/tiers_and_preconditions.md`)

**A chain is a segment in an environment.** A T3, a frame or a tangent may have boundary legs of any
size. The caller knows the rest of the network and supplies what a function needs of it
(`left_boundary=`, `right_boundary=`; in sampling, the messages `incoming_left=`, `incoming_right=`); with nothing supplied a value is that of the chain closed with ones, and a function
that returns a T3 or a frame keeps the legs and takes no environment. Only `squash_tails` closes a leg. Legs of
size 1 are the common case, not something the library assumes (`docs/boundary_legs.md`).

**What a function does with an input that does not meet a precondition is a judgement.** Sometimes
it does the work itself: the manifold's `inner` gauges its operands, and a T3's `norm`
orthogonalizes a copy. Sometimes it raises: the same `inner` on a non-orthonormal frame, or on
tangents at two frames. We have not found a rule that separates the two,
so none is given here. What has been worth weighing:

- whether the input has one meaning as an argument of this function, or a choice would be made on
  the caller's behalf (which frame, which closing vector, a vector or a covector);
- whether the work stays within the function's own operand, or changes something the caller shares
  with other objects (a frame, a point, the legs);
- whether a general function already serves the unprepared input (`TuckerTensorTrain.inner` beside
  `MANIFOLD.inner`);
- whether the state is an ordinary one, or more likely a mistake the caller would want to hear
  about.

Closing a leg, truncating ranks or tying factors inside a function, so that it can proceed, changes
the object it was given. Several silent wrong answers in the library's history came from that, so a
wish to do it is worth raising first. Cases on both sides, with what weighed in each:
`docs/contributor/numerical_contract_catalog.md`.

**A limitation is not a precondition.** Some restrictions come from the implementation and not from
the mathematics: a container that keeps the mode axis last, a case not yet written, fitting
working at boundary size 1 for now. Calling one a limitation where it is stated keeps it from
being read later as part of the design.

**Don't add preconditions or limitations where they are not needed.** Neither is added lightly.
A new precondition needs an argument that the function is mathematically wrong without it. 
A new limitation needs the maintainer's agreement. Helping you fix a downstream bug 
is not a justification for adding a limitation or precondition to a function that is already 
well-defined without it. The optimization and fitting layers are noted exceptions: there, limitations 
may be added more freely.

**Non-minimal ranks, wide boundary legs and stacks are ordinary inputs.** Minimal rank is the kind of property that
could be a precondition, but outside fitting and optimization no function has turned out to need it: we audited this,
expecting the manifold operations to, and none did. A function that is well-defined on one of these inputs and fails on
it has a bug, and the fix goes in that function. Refusing the input, or adding a `has_minimal_ranks` check, is not a
fix. The uniform optimizers' refusal of a non-minimal start is a limitation of their fixed masks, and not a pattern to
copy.

### Where code lives

Frontend, `t3toolbox/*.py`: `tucker_tensor_train` (`TuckerTensorTrain`), `tangent_vectors`
(`T3Frame`, `T3BasePoint`, `T3Tangent`, `T3Cotangent`), and their uniform twins
`uniform_tucker_tensor_train`, `uniform_tangent_vectors`; `corewise_vectors` (the corewise tangents
and cotangents of both layers); `manifold` (the geometries `MANIFOLD`, `COREWISE`, `shared(...)`,
each serving both layers); `fitting`, `optimizers`.

Experimental, `t3toolbox/experimental/`: parts that are still research (edge weights), tested and documented like the rest, whose interface may
change in any release. They import from the library, and nothing in the library imports them.

Backend, `t3toolbox/backend/`: five folders. A module imports only from its own folder and the ones
above it in this table (`tests/test_import_graph.py`). Each folder has its own aim, so take your
examples from the folder you are working in.

| Folder | Holds | Aim |
|---|---|---|
| `base` | `common`, `linalg`, `corewise`, and the contraction interpreters in `contractions` | Supporting utilities. |
| `algebra` | `t3_*`, `tt_*`, `tv_*`, `fv_*`, the uniform twins `ut3_*`, `utv_*`, `ufv_*`, ranks, sharing, augmented frames | Mathematical functions on plain data: arrays, tuples of arrays, integers. Each function is as close as possible to the mathematical function it computes. If you cannot state that function in a line, the code is probably doing more than one thing. |
| `sampling` | the engine (`sampling_variables`, `sampling_steps`); `probing`, `apply`, `entries`, `ut3_sampling`, `utv_sampling`; `jets`, `packing`, `data_preparation` | Every sampling quantity is computed by one engine from a declared graph of rules. The public functions are named entries to it: check the layout, make one call. |
| `optimization` | `geometry`, `optimizers`, `fitting`, `regularization`, ... | The optimizers fit T3s to sampling data by least squares. They see a fit through its model at a point, and reach T3s only through a geometry and the data only through the engine, so one algorithm serves every geometry, layer and kind. Geometries and regularizers are frozen classes whose parameters are fields, since a closure would hide them from the compilation key (`docs/contributor/parameters_not_closures.md`); the mathematics in their methods is also reachable as functions. |
| `reference` | `sampling_definitions` | Dense definitions of the sampling quantities, written to be read and used as test oracles. Shares no code with what it tests. |

**Interpreters.** The library has four: `contract` (grouped index strings), `jet_contract` (the
same, with the jet axes multiplying as truncated polynomials), the sampling engine (a declared
graph of rules) and `match_types` (the types in signatures, `docs/type_patterns.md`). Each replaced a large family of
hand-written, near-identical code with one declared language close to the mathematical notation and
one implementation. They are deliberate designs and the model for any future interpreter. A new one
is a decision for the whole library: it is warranted when one structure recurs across a large part
of the code and a notation can state each case in a line. So a new interpreter is proposed and
discussed first; a small one built in passing to solve a local problem is not what these are.

**What belongs in the backend.** Some users work only on raw `.data` tuples, and the backend aims to
let them do everything the frontend does. Logic that takes thought to get right goes in a backend function they
can find; trivial logic may stay inline in the frontend. Constructing and validating the classes
stays in the frontend.

### Ragged and uniform

Every layer has two representations. **Ragged**: tuples of differently shaped arrays. **Uniform**: the cores padded to common
sizes and stacked into arrays with a leading mode axis, the *supercores*, so that jax can run through the modes with one
compiled step; and boolean masks, which say which slots of the padded rank edges are *real*. The two layers are defined
independently, each by the mathematics of its own objects. Converters go between them; no function of one layer is defined by
the other.

- **Arrays and masks are two objects, and the caller holds both** (`t3toolbox/uniform/`). A function whose answer depends on
  which slots are real takes the masks as a required argument, where `None` says that every slot is real. What can be done to
  each part alone is a method of each. The question that sorts the two: would junk reach the answer?
- **Padding is not part of the object.** The library asks that it is finite, and promises nothing about the padding it
  returns; with nan or inf there, what a function does is deliberately undefined. There is no rule that padding is zero,
  small, kept or cleaned on the way into a function or out of it. The wish for such a rule keeps coming back, and every
  attempt has been a trap: new rules or guards for padding are a decision for the maintainer, and are left out of a change
  made for another purpose.
- **A width is part of the type**, as a shape is of an array. Ranks and real slots, which can have gaps, live in the masks,
  and widths in the arrays, so ranks can change while shapes stay. A function gives back the widths it was given, whatever
  the numbers and the ranks, and objects that are joined or stacked are stored at one set of widths. Only functions whose
  purpose it is change a width (`widened`, `narrowed`, the constructors and converters). Masks on the host are constants
  of a compiled program; masks on jax are data, and one program then serves every rank pattern at those widths.

### Batch axes

The most error-prone part of the library. "Start here" in `docs/batching_and_stacking.md` is the
one-screen model, worth reading before changing anything with batch axes. There are three
independent blocks of leading axes:

- `C`: the stack of base points; on every core and frame.
- `K`: the stack of tangent vectors at one base point; on the coordinates only.
- `W`: the stack of samples; on the sample and its data only.

The order is `W + K + C` throughout the library, with `C` innermost. `C` and `K` are the two that get confused.

**To contract arrays, reach for `contractions.contract`**: `contract('WCa,Caib,WCi->WCb', ...)`, where
an uppercase letter is a group of axes, so the batch blocks are written in the string. Hand-written
einsums have repeatedly broken batching and sharding without anyone noticing, and a `contract`
string can be searched for. A plain einsum is for a contraction that is really trivial, and for code
whose point is to share nothing with the library (the dense reference, a test's ground truth).

### numpy or jax

Which one to use is inferred from the input arrays at the lowest level, so functions carry no
`use_jax` flag. The exception is a constructor with no array input, which takes `use_jax` because
there is nothing to infer from.

### Precision

**A limitation for now:** the library's numbers are tested in numpy in double precision (`float64`) only. Single precision is
carried by the backend and mostly works, but nothing is promised of it yet; we hope to improve on this later. A mix of
precisions in one call is outside normal use and is don't-care, like the padding: giving every array in the precision wanted
is the caller's part, the result may come in any of the precisions given, and nothing is promised about which.

### Tuple orders

`TuckerTensorTrain.data = (tucker_cores, tt_cores)`; `T3Frame.data = (down, up, left, right)`;
coordinates are `(tucker_coordinates, tt_coordinates)`, written `(V, H)`, and a base point's centers
`(Vc, Hc)` likewise; a tangent is `(frame, coordinates)`, a base point `(frame, centers)`. Backend
functions take these tuples in this order. On the uniform layer coordinates and centers are bare
pairs of supercores, read through the frame's masks.

### Connecting cores and subnetworks

The following mental models may be helpful when reasoning about boundaries, and about which cores or pieces of a
network may be joined.

**Do these two legs fit?**

- *Arrows.* For frames, coordinates, and tangents, every edge has an arrow, pointing towards the core being varied.
  E.g., `->L->`, `<-R<-`, and `->H<-`. An arrow leaves one core and enters the next, so `->L-L->` fits, and
  `->L-><-R<-` and `<-R<-->L->` do not. The sampling engine declares its arrows, and a test checks its contractions
  against them (`docs/sampling_variables.md`, "Types"). A plain T3 has no arrows.
- *Real slots must match.* When masks are involved, two legs fit together when their real slots line up exactly:
  `[1,0,0,1,0]` does not fit `[1,1,0,0,0]`, though both have two real slots.

**What should an operation do at the end of a chain?** If you get stuck trying to decide what to do at a boundary,
imagine cutting the chain in two, taking one segment as the environment, and performing the operation on the other.
The cut bond is a boundary now and was interior a moment ago. Does your design handle this easily or is it awkward?
Do the two segments still fit each other afterwards, and is each the same kind of object as the whole? If it is
awkward, see if you can come up with another design that isn't, or raise the issue with the maintainer.

### When you work on...

Considerations that matter in one area only. Each page says more than fits here.

| When you... | Read | Why it matters |
|---|---|---|
| contract arrays | `docs/grouped_contractions.md`; `docs/contributor/contractions_internals.md` §3 | how to write the string; a string that cannot pin a group split needs `len_X=` |
| write a `scan`, `map` or `while` body | `docs/contributor/scan_body_principles.md` | a body that closes over a value that changes between calls silently reuses the old one |
| add an object that is a compilation key or holds precomputed data | `docs/contributor/parameters_not_closures.md`; `docs/contributor/precompute_and_caching.md` (checklist) | hidden identity or caches cause a stale compiled program |
| add a uniform twin of an operation | `docs/contributor/uniform_polymorphism.md` | when to share ragged code and when to write a `ut3_` twin |
| use a transpose or a gradient with respect to cores | `docs/transposes.md` | there are three transposes; the corewise one returns raw cores, because `+` on T3s is tensor addition |
| work on shared factors | `docs/contributor/sharing_internals.md`; `docs/numerical_contracts.md` | grouped operations assume tied factors and silently discard differences |
| work on the exact Hessian | `docs/contributor/curvature_internals.md` | a uniform direction is masked with the frame's masks, not the point's |
| work on weights | `docs/contributor/weighted_internals.md` | a weight batches with the frame, not the coordinates |
| touch boundary legs, a frame's end cores, or where the engine's sweeps start | `docs/boundary_legs.md`; `docs/contributor/boundary_internals.md` | some things hold for every caller today that the code does not rely on; the second page lists them |
| add a check, or weigh whether a function should do the work itself or raise | `docs/contributor/numerical_contract_catalog.md` | precondition versus caveat; cases on both sides; the audit that found no function needing minimal ranks |
| write or change a test | `docs/contributor/test_guidelines.md` | what a test is checked against, and what it does not assert |
| rename or move anything | `docs/contributor/refactoring_methodology.md`; `docs/contributor/naming_rules.md` | |
| write or rewrite a docstring | `docs/contributor/docstring_guidelines.md`; `doctest_style.md` | the reader is a person who knows the subject and not the codebase; an agent tends to undervalue a tensor network diagram |
| write a how-do-I page | `docs/contributor/howdoi_pages.md` | |

## Code style

The style is deliberate and in places unusual. It carries meaning that normalizing it, or running an
auto-formatter, would remove.

### Types in signatures

A signature says what each argument and each return **is**. Python's annotation says what Python can express (an array, a
sequence of arrays, a class, how many parts a tuple has). What it cannot, such as a shape, which axes are stacks, or the space
something lives in, stands beside it in an `Annotated`, as a `Spec` in the library's small language (`docs/type_patterns.md`).

A backend function takes raw data, and spells it out:

    def t3_squash_tails(
            data: Tuple[
                Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
            ],
            left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]] = 'ones',
            right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]] = 'ones',
    ) -> Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], n[i], q[i+1])')],
    ]:  # q[i] = r[i], but q[0] = 1 and q[d] = 1 at a closed end
        s = match_types(t3_squash_tails, locals())

A class states its types once, on its fields. Its name in a signature, and `self`, mean those; an object whose ranks differ has
them written beside the name, on the way in and on the way out:

    def concatenate(
            self,
            other: Annotated[
                'T3Weights',
                Spec(name='tucker_weights', len='d',   elm_shape='C+(n_other[i],)'),
                Spec(name='tt_weights',     len='d+1', elm_shape='C+(r_other[i],)')
            ],
    ) -> Annotated[
        'T3Weights',
        Spec(name='tucker_weights', len='d',   elm_shape='C+(n[i]+n_other[i],)'),
        Spec(name='tt_weights',     len='d+1', elm_shape='C+(r[i]+r_other[i],)')
    ]:
        match_types(T3Weights.concatenate, locals())

`match_types`, the first statement, checks the arguments against the annotations and against each other, and returns the sizes
(`s['d']`, `s['C']`), so a body does not read sizes by hand or check shapes itself. The test suite checks the returns. Together
they are the function's contract.

- **One question: what is this?** Not what it is for. Words that are not a type go in a trailing comment or the docstring.
- **The reader does not have to look a name up.** Raw data is spelled out where it stands, a frame's four stores included, and not
  given an alias. A class is not an alias: it is the object's type, and is used by name as above.
- **What goes in and what comes out.** Every parameter and every return states what the language can say, new ranks included; what
  it cannot say (`q[0] = 1 at a closed end`) is a trailing comment.
- **A table.** An argument stays on one line where it fits (about 125 wide), and lines directly under one another are aligned.
  One that does not fit becomes a block broken at its first bracket, with as much as possible on one line inside, and nothing is
  aligned across it.

Examples and judgement calls: `docs/contributor/signature_style.md`.

### Other conventions

- **One word for one thing.** The library's terms, letters and symbols, with the other names each
  goes by, are in `docs/glossary.md`. It is long: search it for the idea before naming something. A
  thing that has a word keeps it. Needing a new word usually means a new concept, which is worth
  raising before it gets a name.
- **Names** help the user find and understand things; when convention and clarity conflict, clarity
  wins. The grammar and its deliberate exceptions: `docs/naming_conventions.md`.
- **Locals carry their axis layout in a suffix** (`mu_WCa`, `C_aib`), in the same letters as the
  signatures and the `contract` strings.
- **Core names are uppercase single letters** (`D U L R B G V H`): they are the mathematical names.
  A linter will object.

## Documentation

Every text has one reader and answers one question for them: a signature says what an
argument is; a docstring, what the function computes and what to know to call it; a how-do-I page,
how to do a task; a design note, why. Each fact has a natural home, the text whose reader will
look for it; elsewhere, link to it.

What documentation here aims for, most important first:

- **Helpful to its reader.** This outranks everything below.
- **To the point.** Brevity and clarity: the answer first, as short as covers it.
- **Shown more than told.** An example that runs teaches more than a description, and the output
  beside it is what running it printed. Some telling is fine.
- **True to the library.** Checked by running the library; a docstring or a docs page can be wrong.
- **One home for each fact.** Linked from elsewhere, not repeated.
- **Describes the library as it is today.** The reader wants to use the code: tell them what it
  does now. How it came to be has homes of its own: history in the release notes, rationale in the
  design notes.
- **Within reason.** The spirit matters more than the letter.

Each kind has its own page: `docs/contributor/docstring_guidelines.md`, `doctest_style.md`,
`signature_style.md`, `howdoi_pages.md`.

## Errors and checks

Problems come in two kinds by how they are detected, and are treated differently.

- **Structural**, read from shapes: a wrong shape, inconsistent ranks or lengths, mismatched stacks,
  boundary legs that must have one size. These raise, in every mode. A frontend
  class checks that its arrays fit together when it is built; a structural precondition of
  particular functions is checked by those functions.
- **Numerical**, read from the numbers: a frame that is not orthonormal, coordinates that are not
  gauged, two tangents at different frames. These are checked only where the result would be wrong
  without the property (a **precondition**), only in safe mode (the default), and only in the
  frontend.
  `with safety.unsafe():` and a jax trace skip the checks; the numbers are the same either way.

A property that only governs what a result means is a **caveat**: it is documented and not checked,
because checking it would reject legitimate use. Minimal rank is treated this way: outside fitting and
optimization, no function needs it.

A default that would give a wrong answer raises and names the choices, as `x + 1.5` does on a wide
boundary leg.

The backend offers the checkers (`is_orthogonal`, `is_gauged`, the residual functions) and runs
none of them itself; it does not import `safety`.

For users: `docs/numerical_contracts.md`. The record of which property is a precondition and which
a caveat: `docs/contributor/numerical_contract_catalog.md`.

## Verification and testing

What a test aims for, with reasons and examples, is `docs/contributor/test_guidelines.md`. It is the standard for tests here, and
worth reading before writing one. It gives ideas to reason with, not a procedure. In short, a good test is:

- **True to the mathematics.** It holds because of what the function computes, and would hold of any correct implementation.
  The expected value comes from the mathematics, by a route that shares nothing with the function.
- **Simple.** It reads as the mathematics it checks: one claim, which can be said in a line.
- **Strong enough.** A plausible wrong implementation fails it. Its inputs let a mistake show: sizes and ranks that differ, a
  stack, wide boundary legs, cores with no special property, junk in the padding.
- **Fast enough.** Its cost is in proportion to what it claims, so that it is run often.

Strength and speed have a point of enough; simplicity does not.

A test holds a function to what it computes and to nothing more. It does not assert bits, anything about padding, a gauge that is
not the point, agreement between the ragged and the uniform layer, the path of an optimization, or the wording of an error.

Kinds of test to reach for:

| Kind | Good at | Cannot see |
|---|---|---|
| The definition: the dense tensor and a line of numpy, or the dense reference module where a line is not enough. The usual first choice | what the operation means, whatever the representation | the representation (masks, ranks, gauge); large sizes |
| An identity: an adjoint pair, an idempotent projector, a finite difference, a round trip | sizes too large for dense; needs no expected value | a mistake made consistently; it needs an anchor to the definition somewhere |
| A bound, where the answer is not unique: the error of a truncation, the order of a retraction, the rate of a method | what every acceptable answer has, so a better algorithm still passes | which step below is wrong |
| Structure: shapes, exact masks and ranks, what raises | what dense cannot see | the numbers |

Numbers are tested in numpy; the backend computes the same numbers under jax. That a function runs
under jax and `jit` is tested separately, in `tests/test_dispatch.py`; a new function gets a case
there.

Checking is in proportion to the change. While working, run the tests the change can reach.
`tools/run_gate.sh affected` (with `-n N` for N workers) chooses them by coverage: the tests and docstring examples
that executed a function changed since they last ran (seconds for a leaf function, about half the suite
for one the core stands on); add `docs-check`, a minute, when docs or docstrings changed. The full suite
takes about a quarter of an hour on four workers (longer the first time, while jax's compiled programs
are cached on disk) and is for the end of a change with wide reach; CI runs everything on each push. If a result
looks off, dig in or say so: a passing weak test is not evidence.

Tests are `unittest` classes in `tests/`, seeded per test and independent of order. Run them with
the project's Python: `PYTHONPATH=$PWD <env-python> -m pytest tests/<file> -q`.

## How work is done

- **Start from the goal.** Say what a change is for and the smallest thing that serves it. When the
  work grows well past that, it is time to stop and say so.
- **Propose, then build.** The plan and the real decisions come first, in plain words, and the
  maintainer confirms. Work goes in pieces small enough to read.
- **Design from the mathematics.** For an interface or a format, work out the right thing from the
  math, then change the code to match. Consistency with what exists and the cost of the change
  come second. The library is general-purpose: no single use case, the paper's included, is "the"
  use case.
- **A change to a convention reaches far.** An axis order or a signature is relied on by the
  wrappers that delegate to it and by their tests and doctests, so changing one means finding
  every user and running their tests.
- **A commit holds one logical change**, with its tests passing and only the files that belong to it.

There is no standing review process. Work is done in conversation with the maintainer, who asks for
more (a reviewer, a written plan, a fuller test run) when a change calls for it.

## Current state

The work in progress, what is built and what is next: `dev/HANDOFF.md`. This file describes the
library and how to work on it; it does not track status.
