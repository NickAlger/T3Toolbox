# Survey brief, round 2 (common to every lane)

You are one of about a dozen surveyors of the T3Toolbox library (`/home/nick/repos/T3Toolbox`, branch
`graded-messages`), a numpy/jax library for Tucker tensor trains. The maintainer, Nick, is a mathematician and
is running a **simplification arc**. I am the orchestrator. A first survey round reported on the public API; Nick
read the result and corrected its aim. This round follows his correction. What you produce is evidence and
candidates for a discussion between him and me; nobody edits the repository in this phase.

The project guide is `CLAUDE.md` at the repo root (read its Architecture and Code style sections if they are
not already in your context).

## What "simple" means here (Nick's correction, his words)

> Something following a clean mathematical spec is the most simple, and deviations from it or exceptions to it
> are the complexity.

> A problem I have been having more and more is that I cannot follow the code that agents write under the hood.
> There is a clear mathematical operation I'm looking for, and it gets chopped up into a ton of little helpers
> with inscrutable names, layered on top of one another, and patched together in a way I have to think really
> hard about to parse. Nonpublic helpers do not get a pass from the simplicity review just because they have an
> underscore before their name. Obviously there is a tension here between keeping things all in one place
> versus minimizing code re-use. Perhaps the code agents write strikes the right balance from a theoretical
> point of view. From a human point of view the balance is off. And keeping the code, all of it, easy to
> understand for a human is important.

He understands code by matching it to the mathematical structures in his mind. The more the structure of the
code matches the structure of the mathematics, the better.

## What the first round got wrong; do not repeat it

- **"Nothing calls it" is not a reason to cut or shrink anything.** This is a well-featured general library
  for users you cannot see. Do not report usage counts as an argument, and do not propose removing a
  capability, an option, a keyword argument or generality. Code that is unreachable or superseded is dead and
  may be noted as dead; that is all usage tells you.
- **Minimizing the API surface is not the goal**, and neither is minimizing lines. Do not count names or lines
  as if fewer were better. A change is a simplification when it brings the code closer to the mathematical
  statement, and not otherwise.

## Mathematical structure that must be preserved

Any sketch or suggestion you make keeps all of these. Several first-round suggestions weakened one of them and
were rejected for it.

- Vectors and covectors of the data space are different types; converting between them is an explicit Riesz
  map (today the data metric `M = γ · block² · full²`, applied in one place).
- The interpreters (`contract`, `jet_contract`, the sampling engine) are features with complete formal
  languages. The group-size solver in `contract` stays.
- TT boundary ranks are arbitrary ("tails"), so every TT core is a 3-tensor and no function special-cases the
  first or last core. This is a deliberate simplification and is not open.
- **Degenerate points are handled correctly, as an explicit goal**: a T3 whose numerical rank is below its
  structural rank, whose structural ranks are not minimal, or whose boundary bonds are not 1. Rank continuation
  creates such points at every rank increase and warm-starts there without jitter. The pad-safe SVD and its
  relatives exist for this and stay.
- Strict shape typing. A function is one mathematical function with an unambiguous domain and range, stated in
  its signature comments (`NDArray # shape=dW` is not the type `NDArray # shape=d`). An output type that
  depends on a string argument is not acceptable; this is why `probe_*`, `apply_*`, `entries_*` are separate.
- Performance and numerical stability (jit compile keys, shared sweeps, low memory in the CG loop).

Things Nick has said are don't-care, so code that exists only for them is fair to point at: bitwise equality of
floating-point results; the contents of padding in the uniform layer's outputs (the caller supplies finite
input); compatibility with earlier versions.

## A caution about your own judgement

You read code far more easily than a person does, and the code was written by agents like you. So do not judge
by whether *you* can follow it. Use the tests below, which measure what a person has to do.

## The tests

For a mathematical operation (say "the tangent projection", "one alignment pass", "the Riesz map of the data
space", "the left-to-right orthogonalization sweep"):

1. **State the mathematics** in one to four lines, as a mathematician would write it.
2. **Count the openings.** Starting at the entry point, how many *other* function definitions in the library
   must a reader open to see what is computed, and how deep does the chain go? (Leave out the shared
   vocabulary a reader learns once: `contract`, `jet_contract`, `get_backend`, numpy.)
3. **Classify every helper on the path** (private functions, nested functions, lambdas with logic):
   - **M**: a named mathematical sub-step that a mathematician would recognise as a unit (a sweep's per-core
     step, a zipper, a gauge projection). These are good.
   - **F**: a fragment: a piece of its caller's mathematics moved elsewhere, with one caller, that is not a
     meaningful unit by itself. The reader has to reassemble it.
   - **P**: plumbing: layout or form switching, masks, numpy/jax dispatch, jit compile keys, re-wrapping.
   - **V**: validation. **I**: instrumentation (timing, stats, display). **D**: a duplicate of another function.
     **X**: dead.
4. **Read the names.** Does each helper's name say what it is to a mathematician (`_tt_zipper_step`), or name
   an implementation role (`_scored`, `_selected`, `_with_K`, `_modes`, `_phases`, `_rebuilt`)?
5. **Look for interleaving.** In the body where the mathematics lives, how are the lines divided between the
   mathematics and everything else (validation, layout, masks, dispatch, instrumentation)? Is the mathematics
   contiguous, or scattered between the rest?
6. **Look for threading and flags.** Arguments passed down through layers unchanged; flags that select between
   two different computations inside one function (two functions interleaved by `if`).
7. **Look for the same mathematics written more than once**, and for one mathematical object held in more than
   one form.

## Measurements you can use

In `/tmp/claude-1000/s/525195514197/scratchpad/survey2/`:

- `helpers.csv`: every private or nested function of the library: `module, name, line, lines, n_callers,
  callers, calls_out` (callers found statically; a function referenced only by a string, as the sampling
  engine's rules reference its step functions, shows 0 callers and is not dead).
- `entry_fragmentation.csv`: every public function and method: `module, name, line, own_lines, reached,
  private_reached, modules_touched, depth` (library functions reachable from it, how many are private, how many
  modules, the longest call chain). Example: `TuckerTensorTrain.probe` reaches 56 private helpers in 8 modules
  at depth 8; `newton_cg` reaches 71 in 11 modules.
- `fragmentation_summary.txt`: the same by module.
- From round 1, `/tmp/claude-1000/s/525195514197/scratchpad/survey/functions.csv` (per-function docstring,
  signature and code line counts) and the lane reports `lane_*.md` there. Use a round-1 report's **Map** and
  **Call stacks** sections to orient yourself quickly. Its findings were written under the framing Nick has
  rejected; do not carry them over without re-judging them by this brief.

## Rules

- Every statement about the code cites `file:line` and rests on code you read. Docstrings and comments can be
  stale.
- Do not run the test suite. A snippet of a few seconds to confirm a fact is fine:
  `PYTHONPATH=/home/nick/repos/T3Toolbox /home/nick/miniconda3/envs/t3toolbox/bin/python -c "..."`.
- **Do not modify anything under `/home/nick/repos/T3Toolbox`.** No git operations that change state. Write
  only inside `/tmp/claude-1000/s/525195514197/scratchpad/survey2/`.
- Plain words. Define a term where you first use it. Do not coin names for things.

## What to write (unless your lane brief gives a different outline)

Write the report to the file named in your lane brief, in markdown.

1. **Operations.** A table of the main mathematical operations in your area: the operation; its mathematics
   in a line; the entry point (`file:line`); openings and depth (test 2); a verdict: *reads as the
   mathematics* / *followable with effort* / *hard to follow*, with the reason in a phrase.
2. **Helpers.** A table of every private and nested function in your area: name, `file:line`, lines, callers,
   what it does in one line, its class (test 3), and whether its name passes test 4. Then the counts by class.
3. **The hardest cases.** The three to five operations that are hardest for a person to follow. For each:
   - the mathematics;
   - the current code, quoted (enough of the real code, with `file:line`, that Nick can see the problem
     without opening the file; trim docstrings);
   - what, specifically, makes it hard (tests 2 to 7);
   - **a rewrite sketch**: the same operation written as the mathematics, in one place, as real Python in the
     library's style (uppercase core names, axis-layout suffixes on locals, `contract` strings). It must keep
     the behaviour, the options, the typing and the degenerate cases. If you could not keep something, say so;
   - the honest cost: what repetition the rewrite introduces, what it does to performance or the compiled
     program, and what you are unsure of.
4. **Habits.** The recurring habits of construction that make this area hard to follow, each with two or three
   sites. State each so that it could guide someone writing new code here.
5. **Models.** The functions in your area that already read as the mathematics, and what they do right.
6. **Deviations from a clean specification** noticed along the way: special cases, exceptions in a function's
   contract, a mathematical object held in two forms, groupings that do not match the mathematics.
7. **Not determined.**

Your final message to me is at most 400 words: the hardest cases in a line each, the habits, and what
surprised you. The detail is in the file.
