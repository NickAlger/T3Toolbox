# Boundaries: a chain is a segment in an environment

For someone changing a function that touches the boundary legs of a T3, a frame or a tangent, the end cores of a
frame, or the place where the sampling engine's sweeps start. The user page is
[`../boundary_legs.md`](../boundary_legs.md): what the legs are, the two arguments, and what each function does with
them. This page gives the view behind that page, what the code offers today and what it does not, and what is true of
today's callers without being something the code relies on.

## The view

A T3, a frame, a tangent: each is one segment of a larger network. The caller of a function knows the rest of that
network, the **environment**, and supplies what the function needs of it, as arguments. The objects store nothing about it. So

- **a function that returns a value takes the environment**, and with nothing supplied uses vectors of ones;
- **a function that returns a T3, a frame or a tangent keeps the legs and takes no environment**. Only the squash functions close a leg;
- **a transpose or a Hessian takes it**: the covector it returns depends on it;
- **a default names one environment, whatever the size of a leg**. Code that asks "is this leg 1?" to choose a meaning breaks at rank 1.

A default is a convenience, chosen in each function. Without defaults the caller would always name the environment.

Boundary legs of size 1 are the common case. They are not assumed: the layouts allow legs of any size, and a function
that needs something of a leg says so itself
([`../tiers_and_preconditions.md`](../tiers_and_preconditions.md)).

## What an environment contributes

There is no single thing that is "the boundary vector". What the environment contributes at a boundary bond is
whatever the rest of the network contracts to, and its type depends on the function:

| Kind of function | What the environment contributes at a boundary bond | Closed with ones | Open (`'open'`) |
|---|---|---|---|
| linear in the tensor (`to_dense`, a full sum) | a vector on the leg | ones | the identity: its index is the new axis |
| sampling a value (`apply`, `entries`, `probe`) | a vector **per sample**: the engine's `mu` at the cut on the left, `nu` on the right | ones for every sample | the identity |
| a tangent's value `J p` | a **pair**, plain and dot: the environment, and the environment with one of its own cores varied. At a frame the two are in the two bases, of sizes `rL` and `rR` at that end | `[1, 0]` on the left, `[0, 1]` on the right | the identity on the tangent's own leg, zero on the far one |
| a transpose `Jᵀ c` | the plain vectors and the seed; for the probe kind also a **tilde** partner (the environment with the seed at one of its own modes) | ones; a zero tilde | the seed carries the legs |
| second order (the curvature rows of the exact Hessian) | also a **tilde-dot** partner | zero | |
| bilinear (`inner`, `norm`; the coordinate metric, always the identity) | a **matrix** on the pair of legs, which `inner` takes: the environment's Gram matrix | `1 1ᵀ` | the identity matrix |
| truncation, orthogonalization | the same Gram matrix: a truncation is optimal in the environment's metric | not offered: squash first | the identity, always |

Four things follow, and each explains something in the code:

- **Open means the environment is an isometry.** If the rest of a chain is orthogonalized towards the segment, its
  Gram matrix is the identity, and the segment's norm with open legs is the norm of the whole. A wide leg closed with
  a vector `b` is an environment with Gram matrix `b bᵀ`, of rank one. This is why the metric and the gauge of a frame
  take no boundary arguments: they are right for an isometric environment and for no other.
- **A frame has two sizes at each end.** The far legs (`rR[0]`, `rL[d]`) are the legs on which the dot part of a message
  arrives, and the two end cores (`R[0]`, `L[d-1]`) carry it through the segment. On a closed chain it is zero.
- **What a sampled chain contributes to a neighbour's environment** is asked of the engine as `'outgoing_right'` and
  `'outgoing_left'`: a chain's own entries are what arrives at each site.
- **The open form is universal.** Every function above is multilinear in what the environment contributes, so the
  answer for any environment is a contraction of the open result with that environment's data. `apply` with both legs
  open is the segment's transfer matrix `T(w)`, one per sample.

## What is offered today

| | The caller supplies | Where |
|---|---|---|
| open legs | `'open'`, and for a transpose a seed that carries the legs | every function with the two arguments |
| a vector for each closed leg | a vector with stack `C`; in the sampling functions `W + C`, one per sample | the same |
| a message, whose parts may move | the four parts, or as many as are not zero | the sampling functions, and the engine, which also gives the messages that go out |

In the sampling engine the four parts of a message are arguments of the graph (`b_left`, `b_left_dot`, `b_left_tilde`,
`b_left_tilde_dot`, and the same at the right), and a rule's start names the part of its own grade, or a node times one
(the apply kind's seed). They are not contracted into the end cores first, because what differs per sample has an axis the
cores do not have. The steps are the same with and without a message. An open leg runs as extra sample axes.

The parts are the coefficients of one polynomial, in `e1` (the cores move along the direction) and `e2` (the inputs move along
the seed): plain `1`, dot `e1`, tilde `e2`, tilde-dot `e1 e2`, and the jets are further variables of the same kind. Every rule
of the sweeps is the product rule. So whatever a caller passes is the data of some environment, which would not be so if a
caller could set the start of one sweep: in the apply kind `nu_tilde` starts from the seed times `nu`'s start.

**Not covered:** the exact Hessian on the manifold has a term that is an inner product of two chains, and shared Tucker factors
couple all the sites of a group. Neither is a message at a bond.

## True of today's callers, and not relied on

Each line below holds for every call the library itself makes today. None of them is something the layouts or the
engine promise, and code that leaned on one would be wrong for a caller that is already allowed. They are listed
because each has, at some time, been built in by accident or proposed as a simplification.

| What holds for today's callers | What the code does instead of relying on it | A test that fails if it is relied on |
|---|---|---|
| a boundary vector has the stack `C` only, so it could be contracted into the end cores | the vector is the start of the plain sweeps, and may carry `W` | `tests/test_sampling_boundary.py`, vectors that differ per sample |
| the dot, tilde and tilde-dot sweeps start from zero, so the terms through the two end cores could be skipped | a message may start them elsewhere; the engine computes the terms, and the step beyond a chain runs when its outgoing end is read | `tests/test_sampling_messages.py` |
| a base point is sampled whole | a piece of one, with its own centers, is sampled like the whole: the point may be read with its center at any site, so the last center `Hc[d-1]` of the piece meets the `R` basis of what arrives. For `apply` and `entries` this needs centers consistent with the frame; nothing here needs an orthonormal one | `tests/test_sampling_messages.py`, `z` and `g` on a frame |
| what the environment contributes is one vector | a vector is the message that does not move | the same file |
| each end has one size | frames of tensors with wide legs have two sizes at each end | `tests/test_genuine_end_cores.py`, `tests/test_boundary_rule_frames.py` |
| held variables (`mu`, `nu`, `eta` kept across queries) do not depend on the boundary | they do; with an open leg the engine accepts held variables only for values and sums | `TestRaises` in `tests/test_sampling_boundary.py` |
| the apply kind's seed enters at the right end | open legs put the legs on the seed | `TestTransposes` in the same file |
| boundary legs have size 1 | legs of any size are part of the layouts. Only `squash_tails` closes one | `tests/test_boundary_arguments_t3.py`, `tests/test_boundary_arguments_ut3.py` |
| a property that held before a cut, a join or a squash holds after it | shapes survive; gauge, orthonormality and consistent centers do not, and the functions that need them say so | |

## Testing a function that reads boundaries

Because the open form is universal, anything a function computes for some environment can also be computed, slowly,
from open results, and a test written that way states what the function means:

| What is computed | The same from open results |
|---|---|
| a value across a cut | `a(w)ᵀ T_1(w) T_2(w) b(w)`, with `T_i(w)` the open `apply` of each piece |
| a tangent's value across a cut, the tangent varying in both pieces | the top right block of the product of the pieces' block transfer matrices `[[T_L, Ṫ], [0, T_R]]`: `T_L`, `T_R` from the open `apply` of the T3s `(D, L)` and `(D, R)`, `Ṫ` from the tangent's open `apply` |
| a gradient block of one piece, with seeds anywhere | the open transpose of that piece, with the seed with legs that the other piece's open results give |

Two pieces reproduce the whole only in rounds that follow the engine's graph: the plain chains across the cut, then
the values and the seed, then the tilde chains across, then the blocks. One call cannot do it, since a piece's adjoint
chains need the other piece's forward chains first. `TestAcrossACut` in `tests/test_sampling_boundary.py` checks single quantities
against open results; `tests/test_sampling_messages.py` runs the rounds for every quantity, on both layers.
