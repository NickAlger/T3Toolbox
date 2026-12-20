# Stage A4: the transformation laws, from the comments

_2026-12-15, by the orchestrator, for the implementer of stage A4. This stage starts as a spike: find out how far
the idea goes, build that much, and say plainly where it stops. Read `PLAN.md` sections 0 to 3 and 5 first (in
section 5, the row "laws from comments" and the note that begins "Laws:"), then `docs/type_patterns.md`, then
`tests/_typing_laws.py` in full, then this page._

## The idea

A signature comment may declare a space: `P⊗V_i*`, `X`, `X*`, `Y*`, `E`. A space is a claim about how the value
transforms. The library has two transformation laws written out as test helpers (`tests/_typing_laws.py`):

- **the jet law** `s_j -> ell_j s_j`: slot `k` of a jet (`P`) is multiplied by `ell^k`, of a dual jet (`P*`) by
  `ell^-k`, of a dual jet stored flipped by `ell^-(n-k)`;
- **the input law** `w_i -> Delta_i w_i` with every represented value fixed: a mode axis of `V_i` is multiplied by
  `Delta_i`, of `V_i*` by `Delta_i^-1`; a Tucker core, a frame's down store and a tangent's `V` coordinates (`X`)
  by `Delta_i^-1` on the mode axis, their duals (`X*`) by `Delta_i`; a dense tensor of `E` by the inverse on every
  mode, of `E*` by `Delta` on every mode; an entries measurement by the inverse of the product of the `Delta_i`
  at its index, its dual by that product.

A function declared of these spaces must commute with the laws: move each argument by the law of its declared
space, and the result moves by the law of its own. Today four test files apply the two laws to 78 functions, and
for each function a person wrote by hand how each argument and the result move (`moved_args`, `move_out` in the
calls of `assert_law` and `law_error`). So the space is stated twice, once in the comment and once in the test,
and nothing compares the two. A comment could say `X` where the test moves the value as `X*`, and both would
stay green.

**Stage A4 makes the comment the source:** from a function's signature comments (read by the reader of stage A2,
`tests/_signature_comments.py`, which stage A3 has extended to keep each comment's name and space), derive how
each argument and each return moves under each law, and check the function with that. Then the comment's space is
tested, and purpose 6 of the plan holds: "a comment's space is true".

## What to find out first

For the 78 functions that the four files test by hand (`tests/test_transposes_typed.py`,
`tests/test_sampling_typed.py`, `tests/test_type_laws.py`, `tests/test_engine_data_space.py`):

1. How many have comments from which the movement of every argument and return can be derived? What is missing
   where it cannot (no space written; a space the laws do not cover; a shape the reader cannot read; a value
   whose movement depends on something the comment does not say, such as which axis is the mode axis of a packed
   array, or the index of an entries measurement)?
2. Where it can be derived: does the derived movement agree with the hand-written one? A disagreement is a
   finding: either the comment's space is wrong, or the hand-written mover is.

One cheap way to answer both, worth considering before writing new examples: the hand-written tests already
build valid arguments for each function and pass `args`, `moved_args` and `move_out` to `assert_law`. A derived
mover can be compared with the hand-written one on those very arguments (`derived(args)` against `moved_args`,
leaf by leaf; the derived mover of the result against `move_out` applied to the result). Many of those calls pass
a `lambda` around the library function; how many can be traced to the function whose comments are meant is part
of what to find out.

## What to build

- **If most can be derived** (your judgement; say what "most" was): a helper module in `tests/` that, given a
  library function and a law, returns the movers of its arguments and returns from its comments; and tests that
  apply both laws to the functions through it. Where the hand-written test of a function is then fully
  reproduced from the comments, say so, and leave the hand-written test in place: removing tests is the
  maintainer's decision. Functions whose comments do not suffice are listed in the test file with the reason, as
  data, so that the list can only change deliberately.
- **If little can be derived**, fall back, and say so: a test that, for each of the 78 functions, checks that the
  spaces its comments declare agree with the movers the hand-written test uses (a table from mover to space:
  `JetLaw.P` is `P`, `InputLaw.V_star` is `V_i*`, `InputLaw.coordinates` is `X`, and so on), and lists the
  functions whose comments declare no space where the hand-written test implies one.

Either way the deliverable ends with: the 78 functions covered at least as well as by hand; what could not be
derived, listed with reasons; and every disagreement between a comment and a hand-written mover, listed.

## Things to respect

- The laws are homogeneity tests: necessary, not sufficient. The dense oracles stay the primary tests. Do not
  present this as more than it is.
- They hold for the metric-free maps only (forwards, tangents, transposes, the data metric), not for an
  orthonormal frame, a projection or a retraction. A function outside that class is not a finding.
- `P_in` is dropped from the language: input jets are `P⊗V_i` on their own box `F_in[i]`. Many comments still
  write `P_in_i`; read it as `P`.
- `Y*` and `Y` are the measurements and their dual, by kind: probe `P⊗V_i*` per mode, apply `P`, entries `ℝ`.
- A space is optional (`PLAN.md` P12): a comment without one is skipped, not failed. Plain T3 cores have no arrow
  convention and carry no space, although the input law moves a Tucker core; that is a known gap, to list and
  not to fill.
- Do not edit any file under `t3toolbox/`, `docs/` or `examples/`, and do not rewrite any comment: where a
  comment is wrong or lacks a space, that is a finding for Part B. Do not add to the language or the vocabulary.
- You may extend `tests/_signature_comments.py` where needed; its tests and the ratchet's baseline must stay as
  they are. Do not change `tests/_typing_laws.py`'s behaviour for its existing callers.

## How to work

- Expected size: 300 to 500 lines in all. If it is growing well past that, stop and say why: a spike that needs
  much more is itself the answer.
- Environment: Python `/home/nick/miniconda3/envs/t3toolbox/bin/python`, `PYTHONPATH` the repo root; Python 3.9
  and numpy 1.22 must also work. The machine is small: run your new tests and the four hand-written law files one
  at a time; never the whole suite.
- No commit, no push, no `git add`, no `git mv`, no `git stash`, no helper agents. Leave the work in the working
  tree.

## The final message

Return the report as your final message, in markdown (do not rely on a report file): which of the two outcomes
it was and why; the files, with line counts; the count of the 78 by outcome (derived and agreeing; derived and
disagreeing; not derivable, by reason); every disagreement, stated precisely; what would have to be written in
comments for the rest to be derivable; decisions a reader might have made differently; what was noticed and left
alone.
