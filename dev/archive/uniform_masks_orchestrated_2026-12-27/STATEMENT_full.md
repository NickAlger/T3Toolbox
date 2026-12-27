# The uniform layer with masks as data: the statement

What the redesign of the uniform layer means: seven principles with their reasons, three pictures, and what follows
from the principles in each layer. `PLAN.html` says what is being built and what remains; `BUILD.md` says how a piece
is built.

The principles are the thing. The tables of what follows are there so that it need not be worked out again; each row
names the principle it comes from. Where a row seems to force something awkward, go back to the principle and its
reason: a row is only as good as its derivation, and a case the derivation does not cover is a question, not a rule.

## Words

| Word | Meaning |
|---|---|
| supercores | The plain data of a uniform T3: `tucker_supercore`, `tt_supercore` and `shape`. |
| masks | Which slots of each internal edge are in use: `tucker_edge_mask`, `tt_edge_mask`. |
| a uniform T3 | Supercores read through masks. A concept with two parts; no object holds both. |
| slot | One index value of an edge. A slot in use is real; the others are junk slots. |
| widths | The stored sizes `N`, `n`, `r` of the supercores' edges. |
| the raw reading | Supercores read with every slot in use. It is what `None` in place of masks means. |
| chain | A T3 read as a segment of a network, with its two boundary legs. |
| boundary leg | One of the two outer TT edges of a chain: the first and the last. An interior edge is not a leg. |

## The principles

**1. Two parts, no bundle.** A uniform T3 is supercores given meaning by masks. The supercores hold the data: two
arrays, `tucker_supercore` of shape `(d,)+C+(n, N)` and `tt_supercore` of shape `(d,)+C+(r, n, r)`, and
`shape = (N[0], ..., N[d-1])`. The masks say which slots of each internal edge are in use: the `d` Tucker edges and the
`d+1` TT edges, the two boundary legs among them. The caller holds the masks and supplies them late, to the functions
that need them, as it supplies an environment.

*Why.* The ranks of a T3 change during a fit; the sizes of the arrays that store it need not. A compiled program is
fixed by the structure of its arguments and reused for their values. If the masks are part of an object's structure,
every rank pattern is a new program. If they are values inside the object, differentiating the object differentiates
booleans. Kept apart, the masks are ordinary data: one program serves every rank pattern at a set of widths, and a
derivative is taken with respect to the arrays alone. An object that held both would bring back the choice between
those two failures.

**2. The shape is public; the masks are internal.** The shape belongs to the supercores and is static. Two tensors of
different shapes are in different spaces, so a shape mismatch is a structural error everywhere. What is stored past a
real mode size is not part of the tensor.

*Why.* Draw a box around the tensor: the mode edges are the ones that stick out. Their sizes say which space the
tensor is an element of, and that does not change while a fit runs. The ranks are a property of the representation
inside the box: they change, and on interior edges even the choice of which slots carry them is a gauge. So the shape
is known wherever the tensor is, and can be checked from structure in every mode, while the masks are data that only
some computations need.

**3. The backend computes on what it is given.** A backend function takes masks only where its own computation needs
to know which slots are real, and one that takes them may use them as it needs, masking included. One that does not
take them assumes that the masks are already applied and that real slots line up where boundary legs meet. The backend
offers the tools to apply masks and to check that real slots line up, and compares nothing on a caller's behalf.

*Why.* Supercores read raw are a T3 in which every slot is in use, so every multilinear operation has a definite
meaning with no masks at all, and can be specified and tested against a dense computation. A masks argument on such a
function says nothing about what it computes, has to be carried by every caller, and repeats work the caller may
already have done. A comparison inside it could not refuse once masks are traced. Where the result does depend on
which slots are real (an orthonormal basis, a truncation to ranks, a change of form), the masks are part of the
computation and belong in the signature. The thing to avoid is masks in a signature where the computation does not
need them.

**4. The frontend takes the masks wherever masking is meaningful.** An operation whose answer for a uniform T3
depends on its masks is a standalone function, not a method of the plain class, and the masks are a required
argument, with `None` meaning every slot in use. That function applies the masks, checks with the backend's tools that
real slots line up, and calls the backend. Where it is unclear whether an operation needs the masks, it is taken off
the class and made such a function.

*Why.* A user means the uniform T3, not the raw reading of its supercores. A method on the plain class answers for the
raw reading, which is almost never what is meant: an ordinary T3 is not even representable that way, since its
boundary legs of size 1 exist only through masks. Such a method gives a wrong answer with no error, and looks like the
natural thing to call. A required argument puts the question "which slots are real?" at every call where the answer
matters, and `None` is a statement by the caller, not a default that can be forgotten.

**5. A chain is a segment in an environment, and the environment is the caller's.** The two boundary legs are the
chain's interface to it: `r` slots each, and slot `k` is component `k`. A function that returns a value closes each
boundary leg with a vector the caller gives; where none is given the default is ones. A function that returns a chain
takes no environment, and no function moves a boundary leg's slots.

*Why.* A T3 may be one piece of a larger network, and only the caller knows the rest. A value depends on what the rest
sends into the boundary legs, so the caller says; a chain does not, so nothing is asked. The slots of a boundary leg
are the components of that interface: the caller's closing vectors, and the neighbouring piece, are indexed by them. A
function that reordered them would hand back an object that no longer fits what the caller holds. (An SVD or an
orthogonalization does not move the slots of an interior edge either: the old edge is contracted away inside the new
cores, and a new edge takes its place. Both ends of that edge are inside the function.)

**6. A width is storage.** It is how many slots are kept. Ranks live in the masks and widths in the arrays, and a slot
that is not stored is not real.

*Why.* If the shape of a result depended on the values of a mask, a change of ranks would change shapes, and nothing
could be compiled once or traced. So widths come from widths and from integers the caller gives, and making arrays
wider or narrower is a request, never a side effect. It follows that the same uniform T3 can be stored at any width
that holds its real slots, and that two boundary legs fit when the same slots are real, whatever their stored widths.

**7. Junk slots can hold anything.** Nothing is required of what is stored in a slot that is not in use, and nothing
is promised about it, on the way into a function or on the way out.

*Why.* A junk slot has no meaning, so any rule about its content (that it be finite, that it be zero) is a rule about
nothing, and yet it has to be kept at every function boundary: costly to keep, easy to break, and it buys nothing that
applying the masks does not already give. So whoever needs the real entries reads through the masks. If junk is nan or
inf and something then misbehaves, as when a tensor is not equal to itself, that is the caller's to avoid.

## Three pictures

**Supercores and masks, beside the chain and its environment.** The two cases have one form: a main object that holds
the data, and a second piece of data, held by the caller and supplied late, that gives it meaning.

| | Boundary legs | Rank slots |
|---|---|---|
| The main object, where the data is | the chain | the supercores, with the shape |
| What gives it meaning | the environment: what the rest of the network sends into the legs | the masks: which slots of each internal edge are in use |
| Who holds that | the caller | the caller |
| When it is supplied | late, at a function that needs it | late, at a function that needs it |
| What the object stores about it | nothing about its ends | nothing about its ranks |
| An operation that changes the space | follows its own algebra, and the closing vectors follow the same rule | follows its own algebra, and the masks follow the same rule |
| The raw reading | legs open: a tensor with two extra modes | every slot in use: `None` |
| What is public and stays on the object | | the shape |

The parallel is not exact in two places. The environment has a default where it is unambiguous (ones); the masks have
none. And no function that returns a chain takes an environment, while some functions that return supercores take
masks (an orthogonalization, the T3-SVD, a retraction).

**Three kinds of edge.** Mode edges are public and static, and are on the supercores. Interior rank edges are internal,
are in the masks, and are a gauge. Boundary legs are in the masks too, and are the interface to the environment.

**Cutting.** When it is unclear what an operation should do at the end of a chain, cut the chain in two and take one
segment as the environment of the other. The cut bond was interior a moment ago. The two segments should still fit each
other afterwards, and each should be the same kind of object as the whole.

## What follows

### In both layers

| What follows | From |
|---|---|
| The forms, one argument for one mathematical object: supercores are `(tucker_supercore, tt_supercore)`; masks are `(tucker_edge_mask, tt_edge_mask)`, booleans of shape `(d,)+C+(n,)` and `(d+1,)+C+(r,)`; a frame is `(D, U, L, R)` with masks `(down, up, left, right)`; coordinates are `(V, H)`. In the backend `shape` is an argument of its own, after the arrays and before the masks: `ut3_inner(x, y, shape)`. | 1, 2 |
| `shape` is static integers with `N[i] <= N`: never traced, never read from an array's values, and part of a compiled program's key, as the widths are. | 2 |
| Operands that must be tensors in one space have one `shape`. A frontend object holds its own, so there a mismatch is a structural error, raised in every mode, under `jit` too. A backend function of two operands is given one `shape` for both, and cannot see that a caller mixed two. | 2 |
| A function reads an array that has a mode axis through `shape`. `to_dense` returns the tensor, of shape `shape`. | 2 |
| An index of `entries` is a value, not structure: it can be checked only where it is concrete. | 2 |
| Masks may be numpy or jax, concrete or traced. A function that takes masks uses their values in arithmetic at shapes fixed by the widths, so one compiled program serves every mask. A function whose output shape is the ranks (conversion to ragged) needs concrete masks. | 1, 6 |
| A width is never chosen from the values of a mask. A function returns arrays whose widths come from its inputs' widths and from explicit integers. | 6 |
| No function promises zeros in the junk slots of its result, and no test asserts what is left there or puts nan or inf there. | 7 |
| A check that reads values (mask values, an index) is made where they are concrete and skipped where they are traced. | 3, 4 |
| A backend function takes what it uses and returns what it computes or changes; this holds of the shape and of the masks. So `ut3_scale` takes no `shape`, and the T3-SVD, which leaves the shape as it was, does not return it. An unused argument makes a reader wonder what it is for; an input handed back makes them wonder whether it changed. Where a function uses its masks, they stay, without asking whether it could do without them. | a rule of its own, for both layers |

### In the backend

| What follows | From |
|---|---|
| A multilinear function takes the supercores alone and computes on the raw reading. Each is specified and tested against a dense computation with no masks. | 3 |
| Functions take masks where the result depends on which slots are real: an orthonormal basis or a verdict about one; a change of form (to or from ragged, a count); a change of ranks; the few operations that are not zero at zero (the reciprocal of a weight). It is a matter of the result, not of the method: `norm` orthogonalizes inside and takes no masks. | 3 |
| An operation that returns supercores and changes the slot space has two functions, one of the supercores and one of the masks (`ut3_reverse`, `ut3_reverse_masks`). | 1, 3 |
| A function of the supercores alone needs the array shapes it needs: where two operands meet, one width. A caller who holds masks widens first. | 3, 6 |
| No backend function compares the masks of two operands or refuses on what it finds. The tools that compare are public (`ut3_require_same_slots`), for a caller to use. That the masks of two boundary legs fit is a precondition: where it does not hold, what a backend function returns (the masks of a join at a seam, for one) is unspecified. | 3 |
| The sampling engine takes supercores or a frame, closing vectors and messages. It reads the shape, and knows no masks. | 2, 3 |
| What a function of the supercores alone does with junk in rank slots is the caller's: the masks were to be applied first. | 3, 7 |
| A function that takes masks gives a result whose real entries do not depend on finite junk in its operands. With junk that is not finite, nothing is claimed. This is a property of its algorithm, which may need the masks at every step, as a T3-SVD does; masking once on entry does not in general give it. A function is not given masks so that it can mask: a mask applied where the computation does not need it makes the function depend on it, and is then hard to take out. | 3, 7 |
| An argument leaves a signature, masks or any other, only when it is shown from what the function computes that the result is the same for every input that meets the stated preconditions. That it is the same for the objects the library makes, or in the tests, does not show it: a frame a user builds by hand, non-minimal and with gaps, is a valid input too. A counter-example found on the way becomes a test. | 3 |
| Ranks given as integers that exceed a width are refused: integers are structure, and without the refusal a rank would be cut with no error. | 6 |

### In the frontend

| What follows | From | Standing |
|---|---|---|
| `norm`, `inner`, `allclose`, `to_dense`, the sampling operations and the rest are standalone functions with the masks as a required argument. | 4 | settled |
| A function whose operation makes new masks (a join, a direct sum, a reversal, a widening, a truncation) returns the supercores and the masks, and the masks are `None` if none were given. One that leaves the masks as they were returns the supercores alone. So what a function returns depends on the operation, never on whether an argument was passed. | 1, 4, the rule on returns | settled |
| On the plain class stay what holds no doubt: the shape, the widths, the stack shape, `masked`; multiples (`c * u`, `u / c`, `-u`), which are right on junk too; and the operators of tangents at one frame, whose operands share one set of masks by construction. | 4 | settled |
| A function whose result is not supercores (a value, a covector, a tangent at the frame it was given) returns that alone. Masks come back only where the slot space is new. | the rule on returns | settled |
| Finite junk in rank slots does not change a real output of a frontend function, because the function applies the masks. That is what tests check about junk. | 4, 7 | settled |
| Where two boundary legs of two objects meet, the frontend function compares their real slots. That masks fit is a precondition of the same kind as an orthonormal frame: checked in the frontend, never in the backend. Unlike a numerical check it is exact and cheap, so it is made in every mode in which the masks are concrete. | 3, 4 | settled |
| One family of functions serves both layers, as the geometries do: `norm(x)` on a ragged T3, `norm(u, m)` on a uniform one. | 4 | a lean, to be dropped if it makes trouble |
| The names of the classes and of the functions. `UniformTuckerTensorTrain` does not fit a class that holds only supercores. | | open: a naming pass with the maintainer |

### Boundary legs

| What follows | From |
|---|---|
| A boundary leg of a uniform T3 is `r` slots wide, and so are closing vectors, open legs and messages. A leg at its real length is a type error: with gaps among the real slots, nothing says which component goes into which slot. | 5 |
| No special case is made for a boundary leg that an interior edge would not get. In a frame the boundary legs are `left[0]` and `right[d]`. | 5, cutting |
| An operation that changes the leg space does so by its own algebra, the same as on the interior bonds, and the caller's closing vectors change by the same rule. Direct sum: joined end to end. Product: Kronecker. Widening: slots appended. | 5 |
| The uniform layer has no sum, only `direct_sum`. A sum keeps the boundary legs and widens the bonds, and uniform storage gives a leg the bonds' width; and the sum of two chains depends on their environments. Closed by the two closing vectors joined end to end, the direct sum is the sum. | 5, cutting |
| The T3 of a tangent is `v = [a, 0] [L, H; 0, R] ... [L, H; 0, R] [0; b]`: one block order everywhere, the left leg in the first block and the right leg in the second, so its end masks are `mrL[0]⊕False` and `False⊕mrR[d]` and its closing vectors `(a, 0)` and `(0, b)`. It is the T3 of `v`, never of `x + v`. `pushforward` likewise. | 5, cutting |
| Beside each function that builds such a chain there is one that puts it on the point's legs, and one that gives the chain's closing vectors from the point's, so that a user need not know the block order. | 5 |
| The retraction takes no environment: it is the truncation of the tensor with its boundary legs as axes. | 5 |
| A closing vector or a message is a plain array with no mask. | 5 |
| Where two boundary legs of two objects meet (a seam of `concatenate`, the open legs of an inner product, a T3 and a frame in a projection, a transport), the same slots must be real in both. Nothing is matched by order or by count. | 5 |
| Two masks are compared on their common width, and a real slot past the other's width is a mismatch. A width alone is never a reason to refuse. | 5, 6 |
| In a frame the edges also have arrows (`->L->`, `<-R<-`, `->H<-`): the project guide, "Connecting cores and subnetworks". The sampling engine declares and tests them; nothing else does. | a picture |

### What the redesign is for

| What follows | From |
|---|---|
| Rank continuation by the condition numbers of the edges is to be easy: choose new ranks from the old ranks, the shape and the edges' singular values; raise the widths; raise the ranks in the masks; use the same T3 at the higher ranks or widths. Its driver is a later arc. | 1, 6 |
| A rank increase is not a function: it is the same supercores, masked, used with masks that mark more slots. | 1, 6 |
| The uniform layer is defined in its own right. That it equals the ragged layer on the real entries is a kind of test, kept where it costs nothing, not a definition. | 1 |
| An ordinary T3, with boundary legs of size 1, is never supercores read raw. So general boundary legs cannot be dropped from the uniform layer without dropping ordinary T3s. | 1, 5 |
| This is a redesign of how uniform objects and masks work, done whole. Rank ladders that compile once are one consequence, not the purpose. | |

## Known catches

| Catch | What follows |
|---|---|
| Closed with ones, the gradient of a function of the supercores is not zero at junk slots of the boundary legs, even at masked supercores. | A user masks inside the function they differentiate. A covector is read through the masks. |
| The wrong masks for an object: another T3's masks of the same widths. | No function can see it. It is the price of two parts. |
| With `None`, tier 2 and up treats every slot as real: a retraction then keeps the widths as ranks. | `None` is a statement by the caller. |
| A masked frame is orthonormal on its real slots only. | That is why tier 2 takes the masks. |
| Inside compiled code a check on values cannot raise. | Such checks are made by the caller that holds concrete values. |
| A rank that cannot be realized is silently not given: a frame's rank recurrence lowers a bond's rank to what its neighbours allow. | The caller compares the masks it asked for with the masks it got. |
| For a gradient method over the cores, a slot that is zero on both sides of a bond has zero gradient. | After a rank increase the user fills the new slots; a Riemannian method gets its new directions from the frame. |
| Two shapes are two compiled programs. | By design: the shape is static. |
| One edge at a time cannot move along the valid ranks of a closed T3 (`n_0 = r_1` at a leg of size 1). | For the driver arc (`experiments/e7_valid_ranks_connectivity.py`). |
| A message from another piece of a network has no masks, so nothing compares its leg with the receiving one. | The caller's, as the environment is. |
