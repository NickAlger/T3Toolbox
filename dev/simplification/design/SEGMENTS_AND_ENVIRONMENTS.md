# A T3 is a segment in an environment: the intended end state, and what must not be assumed meanwhile

_**2026-12-14: the durable part of this page has moved into the docs**, since notes in `dev/` are archived at the end
of an arc and are not kept up to date after that: for users `docs/boundary_legs.md`, for developers
`docs/contributor/boundary_internals.md` (the view, what an environment contributes, what is offered and what is not,
what holds for today's callers without being relied on, testing across a cut). Nothing in the library, its tests or
`CLAUDE.md` points here. What stays here is the working material for the design of graded boundary messages: the
tiers, the open questions of section 4, and the assessment of section 7._

_Written 2026-12-13 for whoever works on boundaries, the sampling engine or frames after this session: an agent in
a later session, or the maintainer. It records a direction the maintainer has chosen and the reasoning behind it,
so that it is not lost or quietly narrowed. The analysis for the maintainer is `SEGMENT_VIEW.html`; the design it
extends is `SPEC.md` (revision 5); the record of the build is `build_notes.md`._

## 1. The principle, and its status

**The principle (the maintainer's, 2026-12-13).** A T3, a frame, a tangent: each is one segment of a larger
network. The caller of a function is the one who knows the rest of the network, the **environment**, and supplies
what the function needs of it at call time. When the caller supplies nothing, the function uses the default: what
follows from the chain being closed with ones vectors.

**The intended end state** is the complete form of this, called tier 3 below: at the sampling engine's entry the
caller can supply every incoming message at the two boundary bonds, and reads every outgoing one. The maintainer:
"C is the correct end state, eventually, if there are no unforeseen problems."

**What is built first** is tiers 1 and 2 (section 3), in slice 9 of the arc. Tier 3 is a design of its own, to be
done after the arc. It is not optional polish and it is not cancelled by tier 2 being enough for today's callers.

**Why this page exists.** The maintainer's observation, from many sessions over many months: when a general design
is not fully worked out and written down, unstated assumptions creep into the code. The boundary is the standing
example. The layout allowed boundary legs of any size; some functions needed size 1; with no stated principle,
some functions squashed early to repair a caller, others assumed size 1 and gave wrong answers, and more than once
an agent proposed, sometimes confidently and sometimes in a passing aside, to force boundary size 1 everywhere.
The same happened with minimal ranks and with orthogonality. Section 5 lists the assumptions that would do the
same damage here.

## 2. What an environment contributes

There is no single thing called "the boundary vector". The environment's datum at a boundary bond is whatever the
rest of the network contracts to, and its type depends on the function.

| Kind of function | The environment's datum at a boundary bond | Default (closed with ones) | Open (`None`) |
|---|---|---|---|
| linear in the tensor (`to_dense`, a full sum) | a vector on the leg, possibly with axes of its own, which pass to the output | ones | the identity: its index is the new axis |
| sampling a value (`apply`, `entries`, `probe`) | a vector **per sample**: the engine's `mu` at the cut; on the right, `nu` | ones for every sample | the identity |
| a tangent's value `J p` | a **pair**, plain and dot (the environment with one of its own cores varied). At a frame the two are in the two bases: left `[mu, mu_R_dot]`, sizes `rL[a]`, `rR[a]`; right `[nu_L_dot, nu]`, sizes `rL[b]`, `rR[b]` | `[1, 0]`, `[0, 1]` | identity on the tangent's own leg, zero on the far one |
| a transpose `Jᵀ c` | the plain vectors and the seed; for the probe kind also the **tilde** partner (the environment with the seed at one of its own modes) | ones; zero tilde | the seed carries the legs |
| second order (the exact Hessian's curvature rows) | also the **tilde-dot** partner | zero | |
| bilinear (`inner`, `norm`, the coordinate metric) | a **matrix** on the pair of legs: the environment's Gram matrix | `1 1ᵀ` | the identity matrix |
| tools (truncation, orthogonalization) | the same Gram matrix: a truncation is optimal in the environment's metric | `1 1ᵀ`, absorbed first | the identity |

Consequences already visible in what is built:

- **Open means the environment is an isometry.** If the rest of the chain is orthogonalized towards the segment its
  Gram matrix is the identity, and the segment's open-leg norm is the norm of the whole. A wide leg closed with a
  vector `b` is the environment with Gram matrix `b bᵀ`: rank one, not injective. So SPEC's rule 4.1 (the metric
  and gauge functions need each boundary leg open or of size 1) refuses exactly the non-injective environment.
- **The far legs of a frame** (`rR[0]`, `rL[d]`) are the legs of the incoming dot messages, and **the two end
  cores** (`R[0]`, `L[d−1]`) are the cores that carry those messages through the segment. On a closed chain the
  messages are zero.
- **`mu[d]` and `nu[0]`** are the outgoing messages.
- **The open form is universal.** Every function here is multilinear in the environment's data, so any
  environment's answer is a contraction of the open result with that environment's data. `apply` with both legs
  open is the segment's transfer matrix `T(w)`, one per sample; a transpose whose seed carries the legs is the
  adjoint of `cores ↦ T(w)`.

## 3. The three tiers

| Tier | What the caller supplies | Serves | State |
|---|---|---|---|
| 1. Open | nothing, or a seed with legs | the complete first-order interface of a segment, at a cost factor `r_a · r_b` | slice 9 |
| 2. Plain environment vectors | `left_boundary=`, `right_boundary=`: a vector with stack `C`, and in the sampling functions also `W + C`; outgoing `mu`, `nu` are the engine's public chains | sampling a piece without that factor: values; `J p` of a tangent supported on the piece; apply and entries transposes | slice 9 |
| 3. Graded messages | at the engine's entry, per end, the partners: dot, tilde, tilde-dot (and their jets); the engine derives every sweep's start; outgoing messages of every grade are outputs | tangents that vary outside the piece; probe-kind transposes and the exact Hessian across a cut; a driver that composes pieces | **intended; after the arc** |

The frontend's sampling methods stay at tiers 1 and 2. Tier 3 belongs at the engine's entry.

## 4. Tier 3: what is known about it

**The rule that makes it safe.** The caller supplies **environment data**; the engine derives every sweep's start
from it. The caller never sets the start of an individual sweep variable. Reason: on the engine's graph the starts
are not independent. In the apply kind `nu_tilde` at bond `d` is the seed times `nu`'s start; a caller who could
set `nu_tilde`'s start, `nu`'s start and the seed separately could ask for the adjoint of no function. With
environment data as the interface, every datum is the datum of some environment:

- a plain vector per sample `mu_in(w)`: one environment core whose input is the one-hot of the sample index;
- the four grades at one end, independently: with one environment core `E[w]`, input `x_w`, seed `c_w` and
  variation `Ė[w]`, they are `E x`, `Ė x`, `E c`, `Ė c`, arbitrary for independent `x_w`, `c_w`.

A caller can still pass a dot partner from one environment and a plain vector from another. That is a mistake about
meaning, like passing the wrong samples; no datum is invalid.

**Which quantity needs which partner.**

| Quantity of a piece | Incoming data | Stacks |
|---|---|---|
| values `z`; `mu`, `nu`, `eta` | plain | `W + C` |
| `J p` of a tangent that also varies outside the piece | plus dot | `W + K + C` |
| blocks of `g`, `JᵀJ p`, apply and entries kinds | plain, and the seed | `W + C` |
| the same, probe kind | plus tilde | `W + C` |
| curvature rows | plus tilde-dot | `W + K + C` |
| jets | the same data with the jet axes | |

**Composition is in rounds.** Two pieces reproduce the whole when called in rounds that follow the graph: the
plain chains across the cut, then the values and the seed, then the tilde chains across, then the blocks. One call
of the engine cannot do it: a piece's adjoint chains need the other piece's forward chains first. Checked for the
apply value and the blocks of `g` in `../redesign/scout/S3_check.py`, case C5. Tier 3 includes either a driver for
the rounds or a clear statement that the caller runs them.

**What tier 3 still has to work out** (none of this is decided):

1. The form of the record at the engine's entry, and the words for the partners. They are the grades of the engine's
   messages; the names should come from the grammar in `docs/sampling_variables.md`, not be invented beside it.
2. The rule language needs a start that reads an argument. Tier 2 introduces it for the plain chains; tier 3
   declares the same for the other grades.
3. Public names for outgoing chains that are private today (`_Jp.mu_tilde`, `_Jp.nu_tilde`, `_frame.nu_L_dot`).
4. **The point in a piece.** The engine's store `G`, the point's TT cores, is made as `(L[0..d−2], Hc[d−1])`, and
   the apply kind's `z` is `mu[d−1] · Hc[d−1] · xi[d−1] · b_right`. Both assume the piece contains the last site. A
   piece of a base point that stops earlier has no last center: its point rows read `L`, and the point enters
   through the incoming right data.
5. The uniform layer: masks and padded widths for each incoming message; the dot partners are in the other basis.
6. Held variables: `mu`, `nu`, `eta` held across queries depend on the boundary data they were computed with.
7. Whether the metric functions should take a general Gram matrix (a weighted metric at the boundary, which is
   what the experimental edge weights are on interior edges). The zipper already accepts a start matrix.
8. Which side carries the apply kind's seed when a leg is open (today: the right).
9. **A second look at the boundary calls made during the build** (the maintainer, 2026-12-13: they stand, and are
   worth revisiting when tier 3 is designed). Each was decided with only closing vectors and open legs in view:
   - a partial `sum` keeps its legs and contracts only an explicit vector; `t3m` and the truncating products close
     their operands with ones; `+`, `*`, `to_t3`, the retraction and `pushforward` take no boundary arguments;
   - the truncation tools squash a closed leg first; a flag that claims orthogonality (`assume_orthogonal`,
     `already_left_orthogonal`) raises on a wide closed leg;
   - the metric and gauge members accept `'ones'` or `None` and refuse an array (rule 4.1); with two operands the
     default closes a T3 operand with ones and needs the frame's leg of size 1;
   - `squash_tails` on a frame, a base point and a tangent contracts two vectors into the cores carrying the
     tangent's own legs and leaves the far legs alone (in the segment view: the dot parts of the pairs are zero);
   - the optimizers close a T3 start's wide legs with ones; a given start frame with a wide leg raises;
   - rank functions read the arguments only for `None`; the frame's rank members are defined for open legs or legs
     of size 1;
   - a closing vector on the uniform layer has the leg's real length; one real length per leg across a stack.
10. **The default environment: closed with ones, or open?** (the maintainer, 2026-12-14: not thought through yet;
   to be taken up when tier 3 is designed, which is probably the right time). Today the default of every boundary
   argument is `'ones'`, which is what the library always did. Open is the universal form (every other treatment is
   a contraction of the open result) and is the one the metric and the gauge are right for, so with an open default
   rule 4.1 would have no default that raises. At a leg of size 1, which is nearly every call, the two give the
   same numbers and differ only in whether a dense result carries an axis of size 1 for the leg: that axis, and
   every existing call on a wide leg that relies on the closing, is the cost of changing. Not decided; do not
   change the default, and do not write new code that depends on which it is where `None` or `'ones'` can be passed
   explicitly.

## 5. Building tier 2 now and tier 3 later: what must not be assumed meanwhile

Tier 2 is a prefix of tier 3 **only if it is built as tier 3's plain member**: the boundary vector is the start
value of the plain sweeps, a message. Built any other way it is work tier 3 would undo. The assumptions below are
each tempting, each true for every caller that exists before tier 3, and each would have to be found and removed
later, or would give a wrong answer silently. Treat each as stated, and keep its guard.

| # | Assumption that must not creep in | Why it is tempting | The guard |
|---|---|---|---|
| 1 | A boundary vector can be applied by contracting it into the end cores (a squash) | it is the simplest implementation when the vector has stack `C` only | the vector may carry `W`, which the cores do not: a test with a vector that varies with the sample |
| 2 | The dot, tilde and tilde-dot chains start from zero, so the terms through the two end cores, and the last step of each sweep, can be skipped | they are zero on every closed call; skipping saves a step per sweep | the engine does not skip (SPEC section 9); and the cross-cut tests of section 6, which fail if the end cores or the far entries are not computed |
| 3 | A piece contains the last site | true of a whole chain; the `G` store and the apply `z` are written that way (4.4 above) | stated here; in tier 2 a piece of a **T3** is sampled as a T3, and the docs say that a piece of a base point's point is a piece of `x.to_t3()` |
| 4 | The boundary datum is a vector ("the closing vector") | the frontend argument is one | at the engine's entry, write the argument as the plain member of something that can grow; in contributor text say "the environment's data", and "vector" only for the plain member |
| 5 | Each end has one size | at a closed end both bases have size 1 | frames of open tensors already have two sizes at each end, with tests (`tests/test_genuine_end_cores.py`, `tests/test_boundary_rule_frames.py`) |
| 6 | Held variables do not depend on the boundary | the oracle never passes boundary data | stated here and in the engine's docstring; a check, if one is cheap |
| 7 | The seed enters at the right end and the legs are closed there | the apply kind's convention | stated; open legs put the legs on the seed, which a test covers |
| 8 | Boundary size 1 can be forced, or a function may squash on its own to make a caller work | it removes every case above at a stroke | **not an option** (the maintainer, repeatedly, and firmly). Closing happens where a caller asks for it or where a function's own mathematics requires it, and that function says so |
| 9 | A property that held on entry still holds after a cut, a join or a squash | it does for shapes | SPEC section 5 and 4.2: gauge, orthonormality and consistent centers do not survive; the functions that need them say so |

## 6. Pinning tier 3's meaning before it is built

Because the open form is universal (section 2), everything tier 3 will compute efficiently can be computed today,
slowly, from tier-1 outputs. Tests written that way state tier 3's meaning and fail on any shortcut that breaks it:

| What tier 3 will do | The same from tier 1 |
|---|---|
| a value across a cut | `mu_in(w) · T(w) · nu_in(w)`, with `T(w)` the open `apply` of each piece, multiplied |
| a tangent's value across a cut, the tangent varying in both pieces | the product of the pieces' block transfer matrices `[[T_L, Ṫ], [0, T_R]]`: `T_L`, `T_R` from the open `apply` of the T3s `(D, L)` and `(D, R)`, `Ṫ` from the tangent's open `apply`. This reads the far legs and both end cores at the cut |
| a gradient block of one piece from seeds anywhere | the open transpose of that piece with the seed with legs that the other piece's open results give |

Slice 9 should include the first two as tests. They are the specification tier 3 will be built against.

## 7. Does tier 2 now add to, or subtract from, the work of tier 3?

It subtracts, under the conditions of section 5.

| Part of tier 3 | Done by tier 2? |
|---|---|
| The two arguments at the engine's entry, the named entries and the frontend methods, both layers; shape checks; the uniform masks of the plain message | yes |
| A start that reads an argument, in the rule language | yes, for the plain chains; the other grades declare the same |
| Open legs: the outputs' shapes and positions; seeds with legs | yes |
| The meaning stated in the docs; the cross-cut tests | yes |
| The partners' record, names and starts; their uniform masks in the other basis | no |
| Public names for the private outgoing chains | no |
| The point in a piece; held variables and the boundary | no; both are named in section 4 so they are not discovered late |
| The rounds driver | no |

What tier 2 could cost tier 3 is an interface to change. The frontend is safe: tier 3 adds nothing there. At the
engine's entry the argument must be able to grow from a vector to a record without a rename, which is assumption 4.

## 8. Where else this is stated

`dev/HANDOFF.md` (the arc's entry); `SPEC.md` sections 9 and 15; `build_notes.md` (the entry of 2026-12-13);
`SEGMENT_VIEW.html` (the analysis as the maintainer read it). When slice 9 is built, `docs/boundary_legs.md` and
the engine's page `docs/sampling_variables.md` state the meaning for users. The project guide `CLAUDE.md` does not
yet state the arc's principle (layouts are algebraic; requirements are stated at the functions that need them; a
chain is a segment in an environment); adding it there is the maintainer's to decide, and is proposed in the handoff.
