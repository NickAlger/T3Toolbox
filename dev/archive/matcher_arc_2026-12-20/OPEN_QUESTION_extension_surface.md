# OPEN QUESTION — what extension is the fitting layer actually meant to support?

*Opened 2026-08-21, out of the optimization-layer restructuring. A standing question, not a thread:
per `CLAUDE.md` it is unresolved rather than superseded, and must not be archived until it is answered.*

## 2026-12-19: the framing that answers most of this (Nick)

Out of the matcher arc's conversion of the optimizers, and the investigation `dev/optimizers_what_they_know_2026-12-19.html`:

> "it is becoming clear that the purpose of the optimizers is laser focused to least squares fitting of Tucker tensor trains to sampling
> data, and that trying to support more general optimization is complicating things more than simplifying them. Our decisions should start
> from this basic framing. Even more general loss functions really aren't important at this time, and since they are nebulous my lean is to
> not try to support them at this time. When a need arises in the future, we can expand at that time, with better knowledge of what exactly is
> needed. But the thing we don't want to lose are simplifications and decouplings that come with clear internal boundaries. For example
> ... some of the genericity has already paid off internally, with code being reused for corewise vs manifold, apply vs entries vs probes
> (and vs jetted versions), and so on. I think initially the idea was that the optimization layer would be the generic one and fitting would
> be where it gets specialized. Under this new conception, that may no longer make sense, and we should have a look at how the fitting and
> optimization layers fit together."

Read so (the orchestrator's reading; firmness as he gave it): the purpose is the starting point for decisions; not supporting general loss
functions is a lean; the internal boundaries that give reuse are to be kept. He also said that another library's design (his own
`nicks-optimizers` was one example) is not a model to match: "The T3Toolbox optimizers should do what is right for them."

Consequences so far: the backend optimizers state their point as T3 cores (built in the matcher arc, B7b).

**Decided the same day: the fitting mini-arc**, to be done right after the matcher arc completes. The proposal is
`dev/fitting_and_optimization_layers_2026-12-19.html` ("fitting below, the optimizers above"; four steps). His answer: "I like this
organization. Let's do it right after the matcher arc completes as a mini-arc. Responses to questions: 1. Yes. 2. Yes. 3. Yes. Your draft is
fine." That is:

1. Yes to the arrangement: fitting owns the data and the model at a point; the optimizers are algorithms that drive that model; steps 1
   (say it in docs, docstrings and the guide), 2 (the backend `LocalModel`, `local_model`, `point_objective`, `flat_draw` move to the fitting
   side; the optimizers import them) and 3 (remove what served a user's geometry, oracle or batch; the `Regularizer` base and the `draw`
   argument stay), as one piece of work with its own plan.
2. Yes to step 4: the oracle argument goes (`newton_cg(MANIFOLD, batch, x0)`), before the next release.
3. Yes to rewording the guide's line on optimization in `CLAUDE.md` when step 1 is done, with the draft of the page: "The optimizers fit
   T3s to sampling data by least squares. They see a fit through its model at a point, and reach T3s only through a geometry and the data
   only through the engine, so one algorithm serves every geometry, layer and kind." (His word covers this one edit, at that step.)

**Added to the mini-arc on 2026-12-20: the padded start** (from a walk through `aligned_padded_frame` with the maintainer). What the
alignment is, in his words: at a degenerate point the tangent space is a family, one for each limit of tangent spaces of non-degenerate
points; the function selects the one that best approximates a hint in a Galerkin sense, by a fixed-point iteration on projections of the
hint. Its inputs: the degenerate point's subspaces (its frame at minimal ranks), the target ranks, the hint as a projection, the method's
parameters, and (not built) an initial guess for the frame. Found: four versions exist (the algebra functions in `padded_frames.py` and
`uniform_padded_frames.py`; frontend functions in `tangent_vectors.py` and `uniform_tangent_vectors.py` that take the old point and return a
base point; a member of the two backend manifold geometries with another signature, `(x0, x_old, project, hint, ..., timing)`, which exists
only because the optimizers could not call T3 algebra; `padded_start` in the optimizers, which calls the member). His design:

- "we should have the backend algebra functions, frontend twins which match its signature exactly but with frontend objects replacing backend
  ones (e.g., old_frame), the padded_start function, and everything else is deleted."
- **No stack in the alignment loop**: "each element of the stack may require different numbers of iterations to converge. I would prefer that
  the user unstack and call the function on each element individually, then restack ... for now I do not think stacking should be supported
  inside any iterative method which ends based on a numerical tolerance. Even in things like truncated_svd we refuse a stack when a numerical
  tolerance is provided." (The loop stops on the largest movement over the stack, so today an element's result depends on the others.) The
  single pass and the hint-free start have no tolerance and may keep a stack.
- "Do not worry about breaking old releases. The next release breaks almost everything already."

Consequences to carry into the plan: the frontend twins become frame in, frame out (padding the centers is a separate call, which exists;
the default projection by the hint's class goes or is a stated exception); "the frame of the point at its minimal ranks" becomes a stated
precondition; `padded_start` takes the old point and the target ranks, makes the old frame, chooses the layer's algebra function, reads the
sharing groups and pads the centers at each pass, so it lives with the fitting code that knows T3s and not in the file of algorithms; the
`'cone'` reference is rebuilt as `padded_start` from the zero tensor; the guard against a stack that mixes structurally zero and nonzero old
points goes with the stack. **Two questions put to him and not yet answered:** whether the seconds of each alignment pass
(`newton_cg(timing=True)`) may be dropped for the total; whether `newton_cg` loses `padded_from=` in favour of `start_base_point=` with a
separate call of `padded_start`. Also offered: a search for other iterative functions that stop on a tolerance and take a stack.

Not decided and not part of the mini-arc: splitting each optimizer into a blind algorithm and a T3 driver (to look at again when `fit(...)`,
the ladder of ranks, is built). The text below is the question as it stood before; most of it describes a design (`SamplingKind`) that is no
longer in the code.

## The unease

Nick, reviewing the restructuring: *"it feels like there is something off with the architecture here.
Like, we have reached for generic tools rather than carefully considering what we are trying to do, what
we want to support, then crafting a specific architecture with this in mind. Now we have to consider all
these weird cases which the generic machinery technically allows."* The unease predates the
restructuring; the restructuring made it visible.

**The decision is to defer**, on the reasoning that this is hard to settle in the abstract and much
easier with a real downstream requirement in hand. This arc is itself the evidence: it started from a
concrete need — jitting a fit in T3Polynomial — and produced a better answer than speculation would
have. This file exists so the next person starts from the facts rather than re-deriving them.

## The concrete evidence, gathered while it was fresh

**The extension point is already only half-wired.** `t3toolbox/optimizers.py` accepts only the six kind
*strings*; a user-written `SamplingKind` cannot be driven by the frontend optimizers at all. So the
"N sampling kinds" axis advertised in `docs/fitting_and_optimization.md` §1 is, end to end, "six kinds
plus a backend escape hatch that nothing has used." We pay the full price of an open extension point
without delivering it.

**The price, itemized.** Every one of these exists to serve open subclassing, and would mostly evaporate
under a closed set of kinds with explicit registration for a genuinely new operator:

- ten abstract stubs on `SamplingKind`, each needing a message (nine until 2026.3.0 added `corewise_hessian`);
- the mixin lattice (`ScalarOutputKind` / `ProbeOutputKind` × the four sample-layout mixins ×
  `_DerivativesKind`) — which exists to factor behaviour across the six built-ins, not for users;
- `has_block_sumsq`, a flag declaring whether a method is implemented, because Python has no way to say
  "optional method";
- `ValueHashedFields.require_parameters_are_fields`, a guard against a user writing a subclass wrongly;
- the subclass identity questions in `parameters_not_closures.md` → *Honest limits* (a mutated class
  attribute or a monkeypatched method silently defeats the cache).

**What is genuinely load-bearing** and would survive any redesign: value identity for the *parameterized*
built-ins (a `probe_derivatives` kind at order 2 with weight ω is a distinct compiled program), and the
geometry carrying its fixed rank. Those are requirements, not generality.

## The purpose, stated (Nick, 2026-08-21)

> *"the point of the open surface is to allow the user to use our machinery to fit tensors with their
> custom objective function."*

That is much more specific than "open subclassing", and it changes one thing immediately: **the
half-wired frontend is a real gap, not a curiosity.** If the goal is user-supplied objectives, then
`t3toolbox/optimizers.py` accepting only the six kind *strings* is the single thing most in the way —
a user's kind can reach `backend.optimizers` but not `newton_cg(geometry, kind, ...)`.

## Candidate extensions, and what each would cost

Nick's brainstorm, with what the current architecture would require of each. Ordered by how hard they
push on it, easiest first. None of this is a design — it is what a designer would need to know.

### 4. Fusion of several data sources — **fits today**

Fit against apply data *and* probe data *and* entries in one objective. Mathematically clean: the
Gauss-Newton model is linear in the residual, so `JᵀJ = Σ Jᵢᵀ Jᵢ` and the sources just add. A composite
kind holding the sub-kinds as a field is the natural shape, and the identity composes correctly —
verified: a kind whose field is a tuple of kinds compares and hashes by value, and differs when any
sub-kind differs. `sample` / `data` / `residual` become per-source tuples; `sumsq` sums; `transpose`
sums the gradients. Nothing in the current machinery objects.

### 2. Different sampling types — **what the kind abstraction is for**

- **Forward-only probing** — probe output for the last mode only, rather than all `d`. This is not just
  a new kind: the reductions assume `d` outputs, so it needs its own output-shape base beside
  `ScalarOutputKind` / `ProbeOutputKind`. Worth noting it is *not hypothetical* — the T3Polynomial
  surrogate has exactly this asymmetry (its weighted misfit carries a 4:1 reverse:forward multiplicity,
  which makes it a poor judge of a symmetry-constrained model), and forward-only probing is the operator
  that would fix it.
- **Probing by contraction with a structured tensor** — the existing `apply` is contraction with a
  rank-1 tensor; contraction with another T3 generalizes it. A genuinely new operator, whose math is the
  library's own (T3 inner products) but whose sweep is new. This is the strongest single argument for
  keeping the surface open rather than closing it to six.

### 3. Data from a general linear functional — **stresses the interface's shape**

Any linear functional `A·T`; apply / entries / probe are all special cases. The user supplies `forward`
and `transpose`, which is exactly what a `SamplingKind` is — so the *concept* fits perfectly. What does
not fit is the interface's built-in assumption that there is a **reusable frame sweep**:
`precompute(frame, sample) → sweep`, then `forward`/`transpose` consume it. That assumption is where the
library's efficiency comes from, and a general functional has no structure to precompute. Supporting it
means either a documented `sweep = None` path or a second, thinner protocol for unstructured operators —
a real interface question, not a subclass.

### 1. Custom weighting and scaling — **the sharpest stressor, and it hits what was just built**

Two cases that look alike and are not:

- **Static schemes** fit today: `ω[mode, order]` is a field, part of the value identity, folded into the
  compiled program as a constant. That is correct *because* it does not change.
- **Iterate-dependent schemes — weights from the tensor's singular values, or from an estimated Hessian
  diagonal — do not.** They change every Newton step, so as static `aux_data` they would force a
  recompile per step, which is precisely the cost this refactor removed. Making them work means the
  weight moves from **aux to leaf** (traced data), which means the kind stops being purely static and
  becomes a pytree with leaves of its own. That is a genuine design change and it cuts against the
  "parameters are fields, fields are the identity" rule.

  **There is a trap here today.** `_weight_matrix` calls `np.array(weight, dtype=float)`, so passing a
  **jax** array as a weight silently converts it to a host-numpy constant snapshotted at construction.
  For a static weight that is exactly right. For an iterate-dependent one it would silently freeze at
  the first value — the same failure shape as the aliasing bug fixed in `cb36ef9f`, but arriving through
  the front door.

  Also worth keeping straight, because the word collides (`CLAUDE.md` warns about this): a
  singular-value scheme sounds like a **metric** on the tangent — the Grasedyck–Kramer preconditioner,
  which already has machinery in the weighted layer (`T3FrameWeights`, `fv_absorb_weights`) and an
  already-deferred `SingularValueRegularizer` — not a **residual** weight `ω` on the measurements. The
  two enter the math in different places. Whichever a scheme needs, decide which one it is first.

## What this changes about the question

The four together say the surface should probably stay **open**, but that it is open in the wrong
places: closed where it matters (the frontend cannot take a user's kind) and generic where it does not
(arbitrary subclassing, with the hazards catalogued in
[`parameters_not_closures.md`](../docs/contributor/parameters_not_closures.md) → *Honest limits*). A
redesign informed by these would likely narrow the subclass surface and widen the frontend one — closer
to "here is the protocol for an objective, registered explicitly" than to "subclass anything".

## What would answer it

A real downstream case that needs a seventh sampling kind, a custom geometry, or neither. Until then the
honest position is that we do not know whether the extension point should be open, closed, or
registration-based, and closing it now would be designing for imagined users — the same failure the
unease is about.

## What to watch

- Each release that ships the open surface makes closing it more expensive. This release widened it
  slightly: `ScalarOutputKind` / `ProbeOutputKind` became public, because the documented "write your own"
  recipe was wrong without them (it said five operations; there are nine). That was a correctness fix to
  the docs, but it is also a wider promise.
- **2026.3.0 adds a sixth required operation, `corewise_hessian`** (the derivative of the corewise
  transpose, for `hessian='exact'`), so the stub count is ten. Kinds without it keep working for
  Gauss-Newton and fail early, with a structural error, for `hessian='exact'`; the early check reads the
  stdlib `abc.abstractmethod` marker on the base method (the class is not an `ABC`), which is one more
  piece of the open surface's price. A custom geometry likewise needs four more members
  (`curvature_precompute`, `lift`, `lift_transpose`, `tangential_curvature`) for exact mode only, and may
  add the optional, duck-typed `zero_point_frame`.
- If a downstream need turns out to be for a new *geometry* rather than a new *kind*, the answers may
  differ: geometries have four implementations and a much smaller surface.
