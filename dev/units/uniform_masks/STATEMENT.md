# The uniform layer with masks as data: the statement

What the redesign of the uniform layer means: seven principles, three pictures, and what follows from them in each
layer. `PLAN.html` says what is being built and what remains; `BUILD.md` says how a piece is built. This page has no
history in it: how the design got here is in `obsolete/`, which is not to be planned from.

The principles are the thing. What follows from them is listed so that it need not be worked out again, and each row
says which principle it comes from. Where a row seems to force something awkward, go back to its principle. The
maintainer agreed to the principles' spirit, not to every word.

## Words

| Word | Meaning |
|---|---|
| supercores | The plain data of a uniform T3: `tucker_supercore`, `tt_supercore` and `shape`. |
| masks | Which slots of each internal edge are in use: `tucker_edge_mask`, `tt_edge_mask`. |
| a uniform T3 | Supercores read through masks. A concept with two parts. No object holds both. |
| slot | One index value of an edge. A slot in use is real; the others are junk slots. |
| widths | The stored sizes `N`, `n`, `r` of the supercores' edges. |
| the raw reading | Supercores read with every slot in use. It is what `None` in place of masks means. |
| chain | A T3 read as a segment of a network, with its two boundary legs. |
| boundary leg | One of the two outer TT edges of a chain: the first and the last. An interior edge is not a leg. |

## The principles

1. **Two parts, no bundle.** A uniform T3 is supercores given meaning by masks. The supercores hold the data: two
   arrays, `tucker_supercore` of shape `(d,)+C+(n, N)` and `tt_supercore` of shape `(d,)+C+(r, n, r)`, and
   `shape = (N[0], ..., N[d-1])`. The masks say which slots of each internal edge are in use: the `d` Tucker edges and
   the `d+1` TT edges, the two boundary legs among them. They are data. The caller holds the masks and supplies them
   late, to the functions that need them, as it supplies an environment. "Unlike tangents, I don't want a bundled
   container object of both; that is reinventing the previous bundled design."

2. **The shape is public; the masks are internal.** "I'm imagining drawing a black box around the tensor and only its
   externally facing edges are sticking out. The size of those modes is public information, while the internals are
   more private implementation details." The shape says which space the tensor is in, so it belongs to the supercores,
   it is static, and "mismatched shapes are an error because they point to tensors in different spaces". What is stored
   past a real mode size is not part of the tensor.

3. **The backend computes on what it is given.** A backend function takes masks only where its own computation needs
   to know which slots are real, and one that takes them may use them as it needs, masking included. One that does not
   take them assumes that the masks are already applied and that real slots line up where boundary legs meet. The
   backend offers the tools to apply masks and to check that real slots line up, and compares nothing on a caller's
   behalf. The thing to avoid is masks in a signature where the computation does not need them.

4. **The frontend takes the masks wherever masking is meaningful.** "When in doubt, break it out": such an operation
   is a standalone function, not a method of the plain class, and the masks are a required argument, with `None`
   meaning every slot in use. That function applies the masks, checks with the backend's tools that real slots line up,
   and calls the backend. "Norm in the frontend must be a standalone and take a mask with no default."

5. **A chain is a segment in an environment, and the environment is the caller's.** The two boundary legs are the
   chain's interface to it: `r` slots each, and slot `k` is component `k`. A function that returns a value closes each
   boundary leg with a vector the caller gives; where none is given the default is ones. A function that returns a
   chain takes no environment, and **no function moves a boundary leg's slots**. (An SVD or an orthogonalization does
   not move the slots of an interior edge either: the old edge is contracted away inside the new cores, and a new edge
   takes its place.)

6. **A width is storage.** It is how many slots are kept. Ranks live in the masks and widths in the arrays, and a slot
   that is not stored is not real.

7. **Junk slots can hold anything.** "Trying to control the junk slots beyond the seam of a function is a fools errand.
   Data in the junk slots can be anything. If it is nan and that causes unexpected behavior like a tensor not being
   equal to itself, then that is the user's problem."

All seven are the maintainer's and firm, except where a row below says otherwise.

## Three pictures

**Supercores and masks, beside the chain and its environment.** "The supercores are like the chain: the main object
where the key data is stored, but it is only given meaning when another piece of data (the masks) are resolved. They
are unbundled, and masks are supplied late, in the functions that need them."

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
| The forms: supercores are `(tucker_supercore, tt_supercore, shape)`; masks are `(tucker_edge_mask, tt_edge_mask)`, booleans of shape `(d,)+C+(n,)` and `(d+1,)+C+(r,)`; a frame is `(D, U, L, R, shape)` with masks `(down, up, left, right)`. | 1, 2 |
| `shape` is static integers with `N[i] <= N`: never traced, never read from an array's values, and part of a compiled program's key, as the widths are. | 2 |
| Operands that must be tensors in one space have one `shape`. A mismatch is a structural error, raised in every mode, under `jit` too. | 2 |
| A function reads an array that has a mode axis through `shape`. `to_dense` returns the tensor, of shape `shape`. | 2 |
| An index of `entries` is a value, not structure: it can be checked only where it is concrete. | 2 |
| Masks may be numpy or jax, concrete or traced. A function that takes masks uses their values in arithmetic at shapes fixed by the widths, so one compiled program serves every mask. A function whose output shape is the ranks (conversion to ragged) needs concrete masks. | 1, 6 |
| A width is never chosen from the values of a mask. A function returns arrays whose widths come from its inputs' widths and from explicit integers. Wider or narrower arrays are something a caller asks for. | 6 |
| Nothing is required of junk slots, checked, cleaned or promised, on the way in or on the way out. No function promises zeros in the junk slots of its result; whoever reads a result reads it through the masks. | 7 |
| A check that reads values (mask values, an index) is made where they are concrete and skipped where they are traced. | 3, 4 |

### In the backend

| What follows | From |
|---|---|
| A multilinear function takes the supercores alone and computes on the raw reading. Each is specified and tested against a dense computation with no masks. | 3 |
| Which functions take masks: those whose result is an orthonormal basis or a verdict about one (tier 2 and up); those that change the form (to or from ragged, a count); those that change the ranks; the few that are not zero at zero (the reciprocal of a weight). It is a matter of the result, not of the method: `norm` orthogonalizes inside and takes no masks. | 3 |
| An operation that returns supercores and changes the slot space has two functions, one of the supercores and one of the masks (`ut3_reverse`, `ut3_reverse_masks`). | 1, 3 |
| A function of the supercores alone needs the array shapes it needs: where two operands meet, one width. The caller who holds masks widens first. | 3, 6 |
| No backend function compares the masks of two operands or refuses on what it finds. The tools that compare are public (`ut3_require_same_slots`), for a caller to use. | 3 |
| The sampling engine takes supercores or a frame, closing vectors and messages. It reads the shape, and knows no masks. | 2, 3 |
| What a backend function of the supercores alone does with junk in rank slots is the caller's: the masks were to be applied first. | 3, 7 |

### In the frontend

| What follows | From | Firmness |
|---|---|---|
| An operation whose answer for a uniform T3 depends on the masks, to apply them or to compare them, is a standalone function with the masks as a required argument. `norm`, `inner`, `allclose`, `to_dense`, the sampling functions and the rest. | 4 | firm |
| A function that returns supercores always returns the supercores and their masks; the masks are `None` if none were given. | 1, 4 | agreed |
| On the plain class stay what holds no doubt: the shape, the widths, the stack shape, `masked`; and the operators of tangents at one frame. | 4 | agreed |
| Finite junk in rank slots does not change a real output of a frontend function, because the function applies the masks. That is what tests check about junk, with finite junk only. | 4, 7 | firm |
| Where two boundary legs of two objects meet, the frontend function compares their real slots (below). That masks fit is a precondition, "handled in precisely the way we handle numerical preconditions". | 3, 4 | firm |
| One family of functions serves both layers, as the geometries do: `norm(x)` on a ragged T3, `norm(u, m)` on a uniform one. | 4 | a lean: "we are not bound to it if unforseen problems arise" |
| The names of the classes and of the functions are settled with the maintainer in a naming pass. `UniformTuckerTensorTrain` does not fit a class that holds only supercores. | | open |

### Boundary legs

| What follows | From |
|---|---|
| A boundary leg of a uniform T3 is `r` slots wide, and so are closing vectors, open legs and messages. A leg at its real length is a type error: "Since the masks can be gappy, which leg component is supposed to go into which slot?" | 5 |
| No special case is made for a boundary leg that an interior edge would not get. In a frame the boundary legs are `left[0]` and `right[d]`. | 5, cutting |
| An operation that changes the leg space does so by its own algebra, the same as on the interior bonds, and the caller's closing vectors change by the same rule. Direct sum: joined end to end. Product: Kronecker. Widening: slots appended. | 5 |
| The uniform layer has no sum, only `direct_sum`. "The recipe for a user who knows their environment is to direct sum then squash." | 5 |
| The T3 of a tangent is `v = [a, 0] [L, H; 0, R] ... [L, H; 0, R] [0; b]`: one block order everywhere, the left leg in the first block and the right leg in the second, so its end masks are `mrL[0]⊕False` and `False⊕mrR[d]` and its closing vectors `(a, 0)` and `(0, b)`. It is the T3 of `v`, never of `x + v`. `pushforward` likewise. | 5, cutting |
| Beside each function that builds such a chain there is one that puts it on the point's legs, and one that gives the chain's closing vectors from the point's. "It would be more useful to have a function that actually does it, than requiring the user to read the documentation to learn it." | 5 |
| The retraction takes no environment: it is the truncation of the tensor with its boundary legs as axes. | 5 |
| A closing vector or a message is a plain array with no mask. | 5 |
| Where two boundary legs of two objects meet (a seam of `concatenate`, the open legs of an inner product, a T3 and a frame in a projection, a transport), the same slots must be real in both. Nothing is matched by order or by count. "The pin and plug mental model applies whenever masks are involved." | 5 |
| Two masks are compared on their common width, and a real slot past the other's width is a mismatch. A width alone is never a reason to refuse. | 5, 6 |
| In a frame the edges also have arrows (`->L->`, `<-R<-`, `->H<-`): the project guide, "Connecting cores and subnetworks". The sampling engine declares and tests them; nothing else does. | a picture |

### Ranks and their continuation

| What follows | From |
|---|---|
| Rank continuation by the condition numbers of the edges is what this serves, and is to be easy: choose new ranks from the old ranks, the shape and the edges' singular values; raise the widths; raise the ranks in the masks; use the same T3 at the higher ranks or widths. Its driver is a later arc. "The goal here is to make rank continuation lightweight and seamless." | the aim |
| A rank increase is not a function: it is the same supercores, masked, used with masks that mark more slots. | 1, 6 |
| A random tangent stays a draw from the standard normal distribution on the tangent space. | the maintainer |

### Scope

| What follows | From |
|---|---|
| This is the principled, complete redesign of how uniform objects and masks work. Fast padded ladders are one consequence, not the purpose. | the maintainer |
| The uniform layer is defined in its own right. That it equals the ragged layer on the real entries is a nice-to-have and a kind of test, not a definition. | the maintainer |
| An ordinary T3, with boundary legs of size 1, is never supercores read raw: its legs of size 1 exist only through masks. That is welcome: "a structural wall" against weakening general boundary legs. | 1, 5 |
| The order of the build and its implementation are the builder's. "I want to make sure the target is right, but I don't want to micromanage the implementation." | the maintainer |

## Known catches

| Catch | What follows |
|---|---|
| Closed with ones, the gradient of a function of the supercores is not zero at junk slots of the boundary legs, even at masked supercores. | A user masks inside the function they differentiate. A covector is read through the masks. |
| The wrong masks for an object: another T3's masks of the same widths. | No function can see it. It is the price of two parts. |
| With `None`, tier 2 and up treats every slot as real: a retraction then keeps the widths as ranks. | `None` is a statement by the caller, not a default. |
| A masked frame is orthonormal on its real slots only. | That is why tier 2 takes the masks. |
| Inside compiled code a check on values cannot raise. | Such checks are made by the caller that holds concrete values. |
| A rank that cannot be realized is silently not given: a frame's rank recurrence lowers a bond's rank to what its neighbours allow. | The caller compares the masks it asked for with the masks it got. |
| For a gradient method over the cores, a slot that is zero on both sides of a bond has zero gradient. | After a rank increase the user fills the new slots; a Riemannian method gets its new directions from the frame. |
| Two shapes are two compiled programs. | By design: the shape is static. |
| One edge at a time cannot move along the valid ranks of a closed T3 (`n_0 = r_1` at a leg of size 1). | For the driver arc (`experiments/e7_valid_ranks_connectivity.py`). |
| A message from another piece of a network has no masks, so nothing compares its leg with the receiving one. | The caller's, as the environment is. |
