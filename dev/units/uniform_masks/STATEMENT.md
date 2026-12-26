# The uniform layer with masks as data: the statement

What the redesign of the uniform layer means, and the rules in force. `PLAN.html` says what is being built from it and
what remains; `BUILD.md` says how a piece is built. This page has no history in it: how the design got here is in
`obsolete/`, which is not to be planned from.

Where a rule seems to force something awkward, go back to the six sentences and the three pictures: they are the
principle. The maintainer agreed to their spirit, not to every word.

## Words

| Word | Meaning |
|---|---|
| supercores | The plain data of a uniform T3: `tucker_supercore`, `tt_supercore` and `shape`. |
| masks | Which slots of each internal edge are in use: `tucker_edge_mask`, `tt_edge_mask`. |
| a uniform T3 | Supercores read through masks. A concept with two parts. There is no object that holds both. |
| slot | One index value of an edge. A slot in use is real; the others are junk slots. |
| widths | The stored sizes `N`, `n`, `r` of the supercores' edges. |
| the raw reading | Supercores read with every slot in use. It is what `None` in place of masks means. |
| chain | A T3 read as a segment of a network, with its two boundary legs. |
| leg | A boundary edge of a chain: `r` slots; slot `k` is component `k`. |

## The six sentences

1. **A uniform T3 is supercores given meaning by masks.** The supercores hold the data: two arrays, `tucker_supercore`
   of shape `(d,)+C+(n, N)` and `tt_supercore` of shape `(d,)+C+(r, n, r)`, and `shape = (N[0], ..., N[d-1])`, static
   integers with `N[i] <= N`. The masks say which slots of each internal edge are in use: the `d` Tucker edges and the
   `d+1` TT edges, the two legs among them. They are data. The two are not bundled: the caller holds the masks and
   supplies them late, to the functions that need them, as it supplies an environment.
2. **The shape is the tensor's and is public.** On the mode axis, what is stored past a real mode size is not part of
   the tensor.
3. **`masked(u, m)` is the supercores with the masks absorbed**: each mask is a diagonal matrix of zeros and ones on its
   edge. The tensor of the uniform T3 is the tensor of that. Write `P_m` for this map: it is linear, `P_m P_m = P_m`,
   and it is its own transpose. **With every slot in use the supercores are read raw**, as a chain is with its legs
   open. That is what `None` means, and what a function of the supercores alone computes on.
4. **A function takes a mask only if what it computes, or what it asks of its arguments, is not preserved when a T3 is
   extended by zeros.** Where it applies: functions whose result is an orthonormal basis or a verdict about one (tier 2
   and up); those that change the form (to or from ragged, a count); those that change the ranks; the few that are not
   zero at zero (the reciprocal of a weight); and those that ask that two legs fit. It speaks of the result and of the
   preconditions, not of the method: `norm` orthogonalizes inside and is still a function of the supercores alone.
   Every other function is a function of the supercores read raw, and for a uniform T3 it is `F(masked(u, m))`.
5. **A mask is an argument of a function, not a part of an operand.** It names the subspace the function works in.
   Operands in one subspace share one mask argument; a function that relates two subspaces takes two.
6. **A chain is a segment in an environment, and the environment is the caller's.** The two boundary legs are the
   chain's interface to it. A function that returns a value closes each leg with a vector the caller gives, `r` wide;
   where none is given the default is ones. A function that returns a chain takes no environment and never rearranges
   the slots of a leg.

## The three pictures

**Supercores and masks, beside the chain and its environment.** The maintainer: "The supercores are like the chain: the
main object where the key data is stored, but it is only given meaning when another piece of data (the masks) are
resolved. They are unbundled, and masks are supplied late, in the functions that need them."

| | Legs | Rank slots |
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

**The black box.** The maintainer: "I'm imagining drawing a black box around the tensor and only its externally facing
edges are sticking out. The size of those modes is public information, while the internals are more private
implementation details ... The boundary modes are different; those are internal connections to an environment, and the
user must tell us what that environment is." So three kinds of edge: mode edges (public, static, on the supercores);
interior rank edges (internal, in the masks, a gauge); legs (in the masks, the interface to the environment).

**Cutting.** When it is unclear what an operation should do at the end of a chain, cut the chain in two and take one
segment as the environment of the other. The cut bond was interior a moment ago. The two segments should still fit each
other afterwards, and each should be the same kind of object as the whole.

## The rules in force

Firmness is the maintainer's: firm, a lean, or the builder's call. His words are quoted where a rule is his.

### A. The objects

| # | Rule | Firmness |
|---|---|---|
| A1 | Backend forms: supercores are `(tucker_supercore, tt_supercore, shape)`; masks are `(tucker_edge_mask, tt_edge_mask)`, booleans of shape `(d,)+C+(n,)` and `(d+1,)+C+(r,)`. A frame is `(D, U, L, R, shape)` with masks `(down, up, left, right)`. Coordinates and centers are bare pairs of arrays, read through the frame's masks. | firm |
| A2 | The shape is part of the supercores, not of the masks. "It says what the shape of the actual tensor ... is, whereas the edge masks are more of an internal thing". The masks are pure data: nothing in them is static. | firm |
| A3 | No object holds supercores and masks together. "Unlike tangents, I don't want a bundled container object of both; that is reinventing the previous bundled design." | firm |
| A4 | Masks may be numpy or jax, concrete or traced. A function that takes a mask uses its values only in arithmetic at shapes fixed by the widths, so one compiled program serves every mask. A function whose output shape is the ranks (conversion to ragged) needs concrete masks. | firm on the aim |
| A5 | Each kind of object has its own `masked`: supercores with the T3's masks; a frame, centers and coordinates with the frame's masks (over the stack `K` for coordinates); a corewise vector with the point's masks. | builder's call |

### B. The shape and the mode axis

| # | Rule | Firmness |
|---|---|---|
| B1 | `shape` is static structure: integers, never traced, never read from an array's values. It is part of a compiled program's key, as the widths are. | firm |
| B2 | A shape mismatch is a structural error, raised by the backend function in every mode, under `jit` too: operands that must be tensors in one space have equal `shape`; an index of `entries` is within the real mode sizes. "Mismatched shapes are an error because they point to tensors in different spaces." | firm |
| B3 | A function reads every array that has a mode axis through `shape`. What is stored past a real mode size is not part of the tensor. | firm |
| B4 | `to_dense` returns the tensor, of shape `shape`. | follows from A2 |
| B5 | The sampling engine reads `shape` from the supercores or the frame it is given. It knows no masks, and masks are not in its program keys. | builder's call |

### C. Junk slots

| # | Rule | Firmness |
|---|---|---|
| C1 | Junk slots can hold anything, on the way in and on the way out. Nothing is required of them, checked, cleaned or promised. "Trying to control the junk slots beyond the seam of a function is a fools errand. Data in the junk slots can be anything." | firm |
| C2 | Finite junk on the way in must not change a real output: that is a bug. It is the only thing about junk that tests check. If junk is nan or inf and something misbehaves, that is the caller's. | firm |
| C3 | No function promises zeros in the junk slots of its result. Whoever reads a result reads it through the masks. | firm |

### D. Widths

| # | Rule | Firmness |
|---|---|---|
| D1 | A width is storage: how many slots are kept. Ranks live in the masks and widths in the arrays. | firm |
| D2 | A width is never chosen from the values of a mask. A function returns arrays whose widths come from its inputs' widths and from explicit integers. | firm |
| D3 | Wider or narrower arrays are something a caller asks for (`widened`, `narrowed`). Widening appends slots that are not in use, on every edge, the legs included. | builder's call on the names |

### E. Legs

| # | Rule | Firmness |
|---|---|---|
| E1 | A leg of a uniform T3 is `r` slots wide, and so are closing vectors, open legs and messages. A leg of its real length is a type error: "Since the masks can be gappy, which leg component is supposed to go into which slot?" | firm |
| E2 | No function moves the slots of a leg, and no special case is made for legs. Ordering happens only in operations defined to order slots, and only on interior edges, which are a gauge: an SVD may re-base the edge between two cores it holds both ends of. In a frame the legs are `left[0]` and `right[d]`. | firm |
| E3 | An operation that changes the leg space does so by its own algebra, the same as on the interior bonds, and the caller's closing vectors change by the same rule. Direct sum: joined end to end. Product: Kronecker. Widening: slots appended. | firm |
| E4 | The uniform layer has no sum, only `direct_sum`. "The recipe for a user who knows their environment is to direct sum then squash." | firm |
| E5 | The T3 of a tangent is `v = [a, 0] [L, H; 0, R] ... [L, H; 0, R] [0; b]`: one block order everywhere, the left leg in the first block and the right leg in the second, so its end masks are `mrL[0]⊕False` and `False⊕mrR[d]` and its closing vectors `(a, 0)` and `(0, b)`. It is the T3 of `v`, never of `x + v`. `pushforward` likewise. | firm |
| E6 | Beside each function that builds such a chain there is one that puts it on the point's legs, and one that gives the chain's closing vectors from the point's. "It would be more useful to have a function that actually does it, than requiring the user to read the documentation to learn it." | his wish |
| E7 | The retraction takes no environment: it is the truncation of the tensor with its legs as axes; the legs are never truncated and never moved. | firm |
| E8 | A closing vector or a message is a plain array with no mask. What it holds at junk slots meets zeros. | builder's call |
| E9 | A mask says which slots are in use; it is not the environment. The default closing is ones; with masks given, that is ones on the real slots, because the masked supercores are zero elsewhere. | builder's call |

### F. Where two legs meet

| # | Rule | Firmness |
|---|---|---|
| F1 | Where two legs of two objects meet (a seam of `concatenate`, the open legs of an inner product, a T3 and a frame in a projection, a transport), the same slots must be real in both. Nothing is matched by order or by count. "The pin and plug mental model applies whenever masks are involved." | firm |
| F2 | Width is storage here too: a slot that is not stored is not real, so two masks are compared on their common width, and a real slot past the other's width is a mismatch. A width alone is never a reason to refuse. | firm |
| F3 | That masks fit is a precondition, handled as the numerical preconditions are. The backend's functions compare nothing; the backend offers the tools that compare. The frontend's functions use those tools. "Matching masks is handled in precisely the way we handle numerical preconditions, rather than a structural ones." | firm |
| F4 | A check that reads mask values is made where the masks are concrete, and is skipped where they are traced. | builder's call |
| F5 | In a frame the edges also have arrows (`->L->`, `<-R<-`, `->H<-`): the project guide, "Connecting cores and subnetworks". The sampling engine declares and tests them; nothing else does. | a picture, not a rule |

### G. The backend

| # | Rule | Firmness |
|---|---|---|
| G1 | A multilinear function takes the supercores alone and computes on the raw reading. Each is specified and tested against a dense computation with no masks. A caller with a uniform T3 composes: mask, then call. | firm |
| G2 | An operation that returns supercores and changes the slot space has two functions: one of the supercores, one of the masks (`ut3_reverse`, `ut3_reverse_masks`). | builder's call |
| G3 | A function of tier 2 and up takes the supercores and the masks. | a lean |
| G4 | In a function of the supercores alone, two operands that meet need the array shapes they need; a caller with masks compares the real slots, masks, and brings the operands to one width first. | builder's call |

### H. The frontend

| # | Rule | Firmness |
|---|---|---|
| H1 | "When in doubt, move it out." An operation whose answer for a uniform T3 needs the masks, to mask or to compare, is a standalone function that takes the masks, not a method of the plain class. | his rule |
| H2 | In such a function the masks are a required argument, and `None` means every slot is in use. | firm |
| H3 | A function that returns supercores always returns the supercores and their masks; the masks are `None` if none were given. | agreed |
| H4 | On the plain class stay what holds no doubt: the shape, the widths, the stack shape, `masked`; and the operators of tangents at one frame. | agreed |
| H5 | One family of functions serves both layers, as the geometries do: `norm(x)` on a ragged T3, `norm(u, m)` on a uniform one. | a lean: "we are not bound to it if unforseen problems arise" |
| H6 | The class names are settled with the maintainer in the naming pass. `UniformTuckerTensorTrain` does not fit a class that holds only supercores. | open |

### I. Ranks and their continuation

| # | Rule | Firmness |
|---|---|---|
| I1 | Rank continuation by the condition numbers of the edges is the target this serves, and is to be easy here: choose new ranks from the old ranks, the shape and the edges' singular values; raise the widths; raise the ranks in the masks; use the same T3 at the higher ranks or widths. Its driver is a later arc. "The goal here is to make rank continuation lightweight and seamless." | firm on the aim |
| I2 | A rank increase is not a function: it is the same supercores, masked, used with masks that mark more slots. | builder's call |
| I3 | A random tangent stays a draw from the standard normal distribution on the tangent space. | firm |

### J. Scope

| # | Rule | Firmness |
|---|---|---|
| J1 | This is the principled, complete redesign of how uniform objects and masks work. Fast padded ladders are one consequence, not the purpose. | firm |
| J2 | The uniform layer is defined in its own right. That it equals the ragged layer on the real entries is a nice-to-have and a kind of test, not a definition. | firm |
| J3 | An ordinary T3, with legs of size 1, is never supercores read raw: its legs of size 1 exist only through masks. That is welcome: it is "a structural wall" against weakening general boundary legs. | firm |
| J4 | The order of the build and its implementation are the builder's. "I want to make sure the target is right, but I don't want to micromanage the implementation." | his |

## Known catches

| Catch | What follows |
|---|---|
| Closed with ones, the gradient of a function of the supercores is not zero at junk slots of the legs, even at masked supercores. | A user masks inside the function they differentiate, `loss(masked(u, m))`. A covector is read through the masks. |
| A method that compares or counts sees every slot (`allclose`, a same-frame guard, `size`). | Mask before such a call. |
| The wrong mask for an object: `masked` with another T3's masks of the same widths. | No function can see it. It is the price of unbundling. |
| Tier 2 and up with `None` treats every slot as real: a retraction then keeps the widths as ranks. | `None` is a statement by the caller, not a default. |
| A masked frame is orthonormal on its real slots only. | That is why tier 2 takes the masks. |
| Inside compiled code a check on mask values cannot raise. | Such checks are made by the caller that holds concrete masks (F4). |
| A rank that cannot be realized is silently not given: a frame's rank recurrence lowers a bond's rank to what its neighbours allow. | The caller compares the masks it asked for with the masks it got. |
| For a gradient method over the cores, a slot that is zero on both sides of a bond has zero gradient. | After a rank increase the user fills the new slots; a Riemannian method gets its new directions from the frame. |
| Two shapes are two compiled programs. | By design: the shape is static. |
| One edge at a time cannot move along the valid ranks of a closed T3 (`n_0 = r_1` at a leg of size 1). | For the driver arc (`experiments/e7_valid_ranks_connectivity.py`). |
| A message from another piece of a network has no masks, so nothing compares its leg with the receiving one. | The caller's, as the environment is. |
