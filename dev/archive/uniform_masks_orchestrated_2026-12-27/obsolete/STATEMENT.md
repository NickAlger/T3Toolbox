# Uniform objects and masks: the statement

Settled with the maintainer on 2026-12-25, and restated on 2026-12-26 after three of his rulings during the build (the
shape belongs to the supercores; supercores are to masks as a chain is to its environment; junk slots can hold
anything). The plan built on it is `PLAN.html` in this folder. This is the meaning from which the redesign of the
uniform layer is derived. Where a rule below seems to force something awkward, go back to the six sentences: they are
the principle, and the maintainer agreed to their spirit, not yet to every word ("I have not thought carefully enough
about the wording to know if there can be a catch if these are interpreted by the letter").

Words: the **supercores** are the plain data of a uniform T3: its two arrays and its shape. A **chain** is a T3 read as
a segment of a network, with its two boundary legs. A **slot** is one index value of an edge. **Widths** are the sizes
`N`, `n`, `r` of the supercores' edges. The **raw reading** of supercores is the one with every slot in use.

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
   extended by zeros.** That is the rule. Where it applies today: functions whose result is an orthonormal basis or a verdict
   about one (tier 2 and up); those that change the form (to or from ragged, a count); those that change the ranks; and the
   few that are not zero at zero (the reciprocal of a weight). It speaks of the result and of the preconditions, not of the
   method: `norm` orthogonalizes inside and is still a function of the chain. Every other function is a function of the
   chain as it is. For a T3 with a mask, that function is used through `masked`: `F(masked(u, m))`; and a derivative or
   transpose of it is masked on the way out as well, `P_m F^T`.
5. **A mask is an argument of a function, not a part of an operand.** It names the subspace the function works in. Operands
   in one subspace share one mask argument; a function that relates two subspaces takes two.
6. **A chain is a segment in an environment, and the environment is the caller's.** The two boundary legs are the
   chain's interface to it: `r` slots each, and slot `k` means component `k`. A function that returns a value closes each
   leg with a vector the caller gives, `r` wide; where no vector is given the default is ones, on the marked slots when
   the function takes a mask. A function that returns a chain takes no environment and never rearranges the slots of a
   leg.

In sentences 4 to 6, which stand as first written, "a T3 with a mask" is a uniform T3 and "the chain as it is" is the
supercores read raw. They keep their numbers, because the plan, the build log and the step pages cite them by number.

A builder's note on the last clause of sentence 4 ("masked on the way out"): it says what the transpose of `F` after
`P_m` is. Since 2026-12-26 nothing is promised about the junk slots of any result, so it is not a promise about what a
library function leaves there; whoever reads a covector reads it through the masks.

### Supercores and masks, beside the chain and its environment

The maintainer, 2026-12-26: "I think we are converging on an understanding of supercores and masks that is similar to
the chain in an environment idea. The supercores are like the chain: the main object where the key data is stored, but
it is only given meaning when another piece of data (the masks) are resolved. They are unbundled, and masks are
supplied late, in the functions that need them." And of this table: "exactly how I am thinking about it".

| | Legs | Rank slots |
|---|---|---|
| The main object, where the data is | the chain | the supercores, with the shape |
| What gives it meaning | the environment: what the rest of the network sends into the legs | the masks: which slots of each internal edge are in use |
| Who holds that | the caller | the caller |
| When it is supplied | late, at a function that needs it | late, at a function that needs it |
| What the object stores about it | nothing about its ends | nothing about its ranks |
| An operation that changes the space | follows its own algebra, and the closing vectors follow the same rule | follows its own algebra, and the masks follow the same rule (`m.direct_sum(my)`) |
| The raw reading | legs open: a tensor with two extra modes | every slot in use: `None` |
| What is public and stays on the object | | the shape |

Where the parallel is not exact: the environment has a default where it is unambiguous (ones), and the masks have
none (the argument is required), which fits, since the raw reading is common for legs and rare for rank slots; and no
function that returns a chain takes an environment, while some functions that return supercores take masks (an
orthogonalization, the T3-SVD, a retraction).

What the raw reading is for: with every slot in use the supercores do define a tensor, as a chain with open legs does.
Each backend function of the supercores is specified and tested on that reading, against a dense computation with no
masks; it is what `None` means; and it is what sentence 4 speaks of when it says "extended by zeros". It is a fact
about the raw reading, not the definition of a uniform T3.

History of the opening: on 2026-12-25 it read "A uniform T3 is a T3 ... Nothing in it is padding", with the real mode
sizes in the masks. On 2026-12-26 the shape moved to the plain data (`steps/S3_shape.md`), and "a uniform T3" became
the name of supercores read through masks, which is what the library's pages and names have always meant by it.

## The maintainer's rulings, with their firmness

| Ruling | Firmness | His words or reason |
|---|---|---|
| The six sentences are the meaning | firm on the principles; the wording is not vetted by the letter | "Let's go with it." |
| ~~A function that takes a mask returns zeros outside its output mask~~ **Retired on 2026-12-26**, for the mode axis and for the rank masks alike: nothing is promised about what a function leaves in junk slots | his, firm (it had been the builder's call, with his remark "it is easier to remove this constraint later than add it") | Asked whether his words on junk retire this promise: "Yes, retire R3's promise for the rank masks too". A user masks before a bare call; forgetting to mask one's own tensor is the caller's business. |
| Functions of tier 2 and up on the uniform layer require the mask; "every slot in use" is a mask one passes | a lean | |
| Multilinear functions get no form that takes a mask: the user composes, `u.masked(m).norm()` | firm for the backend (2026-12-25). **In the frontend superseded on 2026-12-26** by "when in doubt, move it out" (the row on the frontend below): there the operation is a function that takes the masks as a required argument | |
| This is the principled, complete redesign of how uniform objects and masks work; fast padded ladders are one consequence | firm | "We are taking the time to do the more principled fix" |
| The equivalence of the uniform and ragged layers is a nice-to-have, no longer a rule | firm | "The uniform layer objects are defined in their own right" |
| A uniform T3's legs, closing vectors and messages are `r` wide; a leg of its real length is a type error | firm | "it is ambiguous. Since the masks can be gappy, which leg component is supposed to go into which slot?" |
| That an ordinary T3 (legs of size 1) is never a bare uniform T3 is acceptable, even welcome | firm | it "will create a structural wall" against weakening support for general boundary legs |
| The environment model: objects are chains embedded in an environment; the caller tracks the environment and supplies it; a default environment only where the default is unambiguous | firm (2026-12-25, on the specification's draft 1) | "if there are ambiguities we make the user tell us what environment they want" |
| Slots of a leg are not gathered, defragmented or otherwise moved. Ordering happens only in operations defined to order slots (an SVD, SVD-based orthogonalization, a function whose stated purpose is to gather slots). Elsewhere gaps transform by a natural algebraic rule, as masks concatenate under a direct sum and take the Kronecker product under a product | firm | "I don't like at all these special cases with the boundary legs"; the test is cutting: an operation done on the two pieces of a cut chain must leave them fitting each other and the environment |
| It is incoherent to ask for the sum of two T3s in different environments without saying what the environments are | firm | |
| Rank continuation by the condition numbers of the edges is the ultimate target and very important; its driver is a later arc; this arc makes it easy: choose new ranks from the old ranks, shape and edge condition numbers; increase the widths; increase the ranks in the masks; embed a T3 of lower ranks or widths in the higher | firm on the aim, "no strong feelings on the software mechanics ... as long as it is easy to do" | "The goal here is to make rank continuation lightweight and seamless." |
| `to_dense` takes an optional `shape=` | his suggestion | "such a common operation" |
| A random tangent stays a draw from the standard normal distribution on the tangent space; if that cannot be kept, the draw is kept in another function | firm | |
| `PackedVectors`: my call; a generalization to `PackedTensors` is planned for a later arc | my call | |
| The build order: my call | my call | "I want to make sure the target is right, but I don't want to micromanage the implementation." |
| The uniform layer has no sum, only `direct_sum`; the sum is how the result is closed | firm (2026-12-25, last round) | "this does seem the most principled design. Let's do it. The recipe for a user who knows their environment is to direct sum then squash." |
| The chain of a tangent has no default closing; a tangent's own `to_dense(a, b)` closes it for the user | agreed | |
| Widening a chain widens its legs, and a caller who holds closing vectors pads them | agreed | |
| The pin and plug model applies whenever masks are involved | firm (2026-12-26) | "The pin and plug mental model applies whenever masks are involved. Note that t3svd and orthogonalization setting internal edges to prefix order is not a pin and plug violation: suppose the edge G1-G2 has gappy pins and we do G1=U-S-Vt with the U-S and S-Vt edges prefix by construction. Then we set G1'=U and G2'=S-Vt-G2 and find the new representation G1'-G2' whose edge has prefix pins." He had read the plan's choice M3 (seam masks combine) as being about padded widths; M3 is withdrawn. His earlier words on a seam (2026-12-22): "like trying to plug in a cord to a plug that doesn't match because the pins are in the wrong locations". |
| Width is storage: two legs fit when their real slots are at the same slot numbers, and a slot that is not stored is not real | firm (2026-12-26, after a detour) | "Alright, you have convinced me. Go with width as storage." He had first ruled "we should outlaw unequal widths"; the implementer of piece 2g then built that, and what it cost changed his mind: a tangent's own T3 (twice as wide) could not be projected at its own frame; a frame of two leg widths accepted no T3; the aligned augmented frame could not be given the projection its docs show; a user of raw data had no public transport. The reason it is the consistent reading: everywhere else in this design a width is how many slots are stored (ranks live in masks, widths in arrays; `widened` gives the same object), and uniform storage gives a leg the bonds' width, so two objects of different interior widths have legs of different widths although the legs are the same. |
| **That masks fit is a precondition, handled as the numerical preconditions are.** The backend's functions of the chain take no masks and compare nothing; the backend offers the tools that compare (`ut3_require_same_slots` is the first). In the frontend, an operation on several objects is a module function with the masks as optional keyword arguments, and it uses those tools inside | decided (2026-12-26), after a count of where "mask, then call" is a trap (`census/D_several_operands.md`, `reports/MASK_THEN_CALL.html`: 43 frontend methods, and chains through operations that return a chain) | "In the backend, we use the first option, but we also supply checking tools which the user may use to assess whether their masks fit together properly. In the frontend, we use the third option, and within the function the backend checking tools are used. If we do this, matching masks is handled in precisely the way we handle numerical preconditions, rather than a structural ones. And this kind of makes sense if masks are now traced data. This approach would be forced if the masks were float rather than bool. The only difference is that I think it is safe to do the mask checks in frontend." Open, his words: whether a method on several operands "independently earns its place on the plain class, like direct_sum. I would say probably not in most cases? Having a uniform_sum(u,v,m1=,m2=,...boundary stuff...) function replace the direct_sum method could be good. I'm not sure." For step 7. |
| **The shape is part of the plain data object, not of the masks**; mismatched shapes are an error | firm (2026-12-26) | "Bundling the shape with the plain class seems clearly right to me. Let's move it off the masks object onto the plain data object. It is a very different sort of thing from the edge masks. It says what the shape of the actual tensor (embedded in the ambient space; not its cores) is, whereas the edge masks are more of an internal thing which control the numbers that the tensor contracts to. I'm imagining drawing a black box around the tensor and only its externally facing edges are sticking out. The size of those modes is public information, while the internals are more private implementation details, if viewed from a high enough level of abstraction. The boundary modes are different; those are internal connections to an environment, and the user must tell us what that environment is. ... Shape goes off the masks and onto the plain data, and mismatched shapes are an error because they point to tensors in different spaces." And on the history: his research code before this library had weights and masks together as traced float data; he split them to ask what the rank is, to make sure real slots line up, and to save storage. "I think this separation of masks and weights is correct. But the design where the shape is part of the plain object and seen differently from the internal masks is also right." |
| **The frontend: "when in doubt, move it out".** An operation whose answer for a masked object needs the masks (to mask, or to compare) is a standalone function that takes the masks as arguments, not a method of the plain class | his rule (2026-12-26), for step 7; given after the builder proposed keeping plain methods wherever an operation is a function of the chain alone | "This still leaves the footguns that initiated this conversation. In the frontend I think the rule should be: 'when in doubt, move it out'. In other words, move the operation from a method to a standalone function, which takes masks as optional arguments. uniform_norm, uniform_inner, uniform_allclose, ..." **Settled with him the same day:** (a) the masks are a required argument, with `None` meaning every slot is real ("Good idea. Make the masks required with None meaning all real slots."; firm); (b) a function that returns a chain always returns the chain and its masks, the masks `None` if none were given ("Ok"); (c) what stays on the plain class is what holds no doubt: the shape, the widths, the stack shape, `masked`, and the operators of tangents at one frame ("Ok"); (d) one family of functions serving both layers, as the geometries do, so that `norm(x)` works on a ragged T3 and `norm(u, m)` on a uniform one: a lean ("Yes, tentatively let's do this; with the caveat that we are not bound to it if unforseen problems arise"). |
| Junk slots can hold anything; no rule about them is enforced, on the way in or on the way out | firm (2026-12-26), in line with his ruling of 2026-12-23 (finite junk that changes a real output is a bug; nan in padding is the user's responsibility) | "Forcing junk to be finite is a neverending headache that has caused us considerable problems in the past trying to enforce. There are lots of traps with this. Trying to control the junk slots beyond the seam of a function is a fools errand. Data in the junk slots can be anything. If it is nan and that causes unexpected behavior like a tensor not being equal to itself, then that is the user's problem; they are responsible for making sure the inputs are finite." Open, asked of him: whether this retires rule R3's promise that a function that takes a mask returns zeros outside its output mask. |
| Supercores are to masks as a chain is to its environment; "a uniform T3" names supercores read through masks, with no class for the pair | firm (2026-12-26) | The quotes and the table above. On a bundle: "unlike tangents, I don't want a bundled container object of both; that is reinventing the previous bundled design." On the builder's earlier sentence "the supercores are a T3": "I'm not sure if ... is the right way to think about it." |
| The T3 of a tangent: `v = [a, 0] [L, H; 0, R] ... [L, H; 0, R] [0; b]`, so the left leg is the first block and the right leg the second (`mrL[0]⊕False`, `False⊕mrR[d]`); a piece of the chain must be the same kind of object as the whole | firm (2026-12-26) | his derivation; the test is cutting the chain in two and treating one piece as the environment |
| `utv_to_ut3` and `to_ut3()` return the T3 of the tangent `v`, not of `x + v`; for `x + v`, add the point's coordinates first | firm (2026-12-26) | |
| One block order, used consistently; if the ragged layer is not consistent, pick one for uniform and note the ragged layer for later | firm (2026-12-26) | "I don't care which one, but I do care that we pick one and use it consistently." The ragged layer is not consistent (`tv_to_t3` against `t3_pushforward`); uniform uses `[[L, H], [0, R]]` for both. |
| A function that puts a tangent's chain on the point's legs, and does the convention for the user, is wanted | his wish (2026-12-26) | "The user has no idea which convention we are using. It would be more useful to have a function that actually does it, than requiring the user to read the documentation to learn it." |
| A non-minimal start: later the optimizer may reduce it itself | a remark | "The point of the initial guess is to give a point on the manifold to start from; the representation in terms of cores is irrelevant." |

## What follows from them

| Rule | From |
|---|---|
| `x + y` and `x - y` are not operations of uniform T3s: a sum widens the bonds and keeps the legs, and a uniform T3's legs are as wide as its bonds. `direct_sum`, `2 * x`, `x / 2`, `-x` stay. | 1 |
| **Legs follow the operation's own algebra, the same as the interior bonds, and the environment follows it too.** Direct sum: the legs and the masks are joined end to end, and the result is closed by the operands' closing vectors joined end to end. Product: Kronecker products of all three. The T3 of a tangent, and `pushforward`: the two-block triangular chain `[[L, H], [0, R]]` at every site, the ends included; its legs are two blocks wide; the left leg is the first block and the right leg the second (end masks `mrL[0]⊕False` and `False⊕mrR[d]`), and at a cut inside the chain both blocks are in use; it is the tangent's tensor when closed by `(a, 0)` on the left and `(0, b)` on the right. Widening a chain is a direct sum with nothing: new slots are zeros and unmarked. The method of the mask with the same name returns the new masks, the end rows by the same rule as the rest. | 6; the maintainer's objection to a special rule for legs |
| **A mask says which slots are in use; it is not the environment.** The default closing, ones on the marked slots, is carried through an operation only when the operation's algebra takes ones to ones: the direct sum, the product, widening, reversing, cutting and joining. The two-block chain of a tangent is the example to keep in mind. Closed with ones on every slot it is another tensor. Its end masks mark one block at each end, and that is a fact about the chain, not a choice of environment: the left leg can only be in the first block (no core varied yet) and the right leg only in the second. With those masks, ones on the marked slots is the point's default closing, and a caller's `a`, `b` become `(a, 0)`, `(0, b)`. A piece cut from the chain has both blocks in use at the cut, and the masks of a piece come from cutting the chain's masks, never from applying the end rule to a piece (prototype P4a did the latter, and its two pieces no longer fitted: one marked the second block at the seam and the other the first). | 6; the test by cutting |
| **There is no sum with shared legs on the uniform layer.** Uniform storage makes a leg as wide as the bonds, and such a sum widens the bonds and keeps the legs. `direct_sum` is the addition of chains: closed by the two environments joined end to end it is the sum of the two closed tensors, and for two T3s in one environment `a` that is `(a, a)`. It is also the only sum compatible with cutting: direct sums of the pieces, joined, are the direct sum of the wholes, while a shared-leg sum of pieces has cross terms. `squash_tails` closes the legs of the result when one slot is wanted. | 1, 6 |
| **A function that returns a chain on the same legs leaves them exactly as they were**: slots and end masks. The orthogonalizations, the T3-SVD, the retraction and the frames re-base interior edges, which are a gauge, and return prefix masks there; a leg is not interior. In a frame the legs are `left[0]` and `right[d]`; `right[0]` and `left[d]`, the end cores' outer legs, are bases like any other. | 6; found by prototypes P1 and P3 |
| **The retraction takes no environment.** It is the truncation of the shifted tensor *with its legs as axes*, to the interior ranks: the legs are never truncated and never moved. Closing does not commute with it. In uniform storage the shifted tensor is the two-block chain, and the result's legs are its first block on the left and its second on the right: two fixed slices. | 6; `docs/boundary_legs.md` says the same of the truncations |
| An operation with two independent halves (`reverse`, `segment`, `concatenate`, `direct_sum`, `stack`, `unstack`) is a method of the chain and a method of the mask. | 1, 2 |
| The real mode sizes, `shape`, are part of the masks, and stay static integers. A uniform T3's own mode sizes are `(N, ..., N)`. | 1, 2 |
| A function of chains returns chains whose widths come from its inputs' widths and from explicit integers, never from ranks. The uniform T3-SVD keeps its widths and returns new masks. | 1 |
| Masks may be numpy or jax, concrete or traced. A function that takes a mask uses its values only in arithmetic at shapes fixed by the widths, so one compiled program serves every mask. A function whose output shape is the ranks (conversion to ragged) needs concrete masks. | 4 |
| What a function that takes a mask is given outside the mask is ignored. It can be anything: nothing is required of it, checked or cleaned, and if it is not finite, what follows is the caller's. (The first wording said it "has to be finite"; the maintainer, 2026-12-26: "Forcing junk to be finite is a neverending headache".) | 3, 4 |
| **Pins and plugs.** Wherever two masked legs meet (a seam of `concatenate`, the open legs of an inner product, an ambient T3 and a frame in a projection), their real slots must be the same slots; a mismatch is refused, when the masks are concrete. **Width is storage**: a slot that is not stored is not real, so the two masks are compared on their common width and a real slot past the other's width is a mismatch (`[1,0,1]` fits `[1,0,1,0,0]`, not `[1,0,0,0,1]`). A width alone is never a reason to refuse; with every slot real, two legs of different widths do not fit, which is the ragged layer's shape error. Slot `k` meets slot `k`; nothing is matched by order. A closing vector is a plain array with no mask: what it holds at slots that are not real is ignored. | the ruling of 2026-12-26 below |
| **Ranks live in the masks and widths in the arrays, and raising either is one call on each object.** Wider arrays: a method of the chain and of the mask (zeros and unmarked slots appended on every edge, the legs included). Higher ranks: a method of the mask that marks more slots on the interior edges; the legs are not its business. The same T3 at the higher ranks or widths is `masked(u, m)`, widened, used with the new masks. Choosing the new ranks reads the singular values of the edges (a function of both, traced masks allowed) and applies the existing rule on the host. | the ruling on rank continuation |
| The sampling engine takes chains and `r`-wide closing vectors, and knows no masks. | 4, 6 |
| A uniform T3 and the ragged T3 with the same cores are the same T3 in two storages. Cutting a masked T3 out to ragged commutes with a function where that is convenient: a kind of test, not a definition. | 1 |

## Known catches

- **The gradient of a function of the chain, closed with ones, is not zero on the padded slots of the two boundary legs**,
  even at a masked chain (measured: `experiments/e5_standalone_chain.py`). The function really depends on those slots. So a
  user masks inside the function they differentiate, `loss(u.masked(m))`, and library code that needs a transpose for a T3
  with a mask masks it on the way out, or closes the legs with the end masks (sentences 4 and 6).
- **An ordinary T3 is never a bare uniform T3**: legs of size 1 exist only through a mask.
- **Tier 2 and up on a bare chain fails silently**: a retraction without masks truncates to the widths, so the ranks grow to
  the padded sizes. Hence the required mask.
- **Each kind of object has its own `masked`**: a T3 with its masks; a frame, a base point's centers and a tangent's
  coordinates with the frame's masks (over the stack `K` of the coordinates); a corewise vector with the point's masks.
  A masked frame is orthonormal on its marked slots only, which is why tier 2 takes the mask.
- **A method of the chain compares and counts everything.** `allclose`, a same-frame guard, `size` see every slot. Nothing is promised about what a function leaves in junk slots (2026-12-26), so both what the library returns and
  what a user built are masked before such a call.
- **Found by applying the statement to all 309 existing method names** (`census/A2_placement.md`, section 3): fourteen
  catches, of which the ones that changed a wording are folded in above.
- **A rank increase is not a function.** It is `masked(u, m)` used with wider masks: the newly marked slots hold zeros
  (prototype P1 found a `grow(u, m, new_m)` that never read `new_m`). For a gradient method over the cores a slot that is
  zero on both sides of a bond has zero gradient, so the user fills the new slots; a Riemannian method gets its new
  directions from the frame.
- **The real mode sizes are static**, so two masks of different `shape` are two compiled programs, the all-true mask of a
  bare chain included.
- **Inside compiled code a check on mask values cannot raise.** Prototype P3 turned the library's refusals (a target below
  the old ranks, an increase above the width given for it) into a traced flag; where it is false the numbers are garbage
  and nothing says so. The specification's choice: such checks are made by the host caller, which holds concrete masks
  between compiled calls, and are skipped inside a user's own `jit`, as the numerical checks are.
- **A rank that cannot be realized is silently not given.** A frame's rank recurrence lowers a bond's rank to what its
  neighbours allow, and with masks as data the function simply returns the lower mask (prototype P2: a TT rank of 4 was
  asked on a bond whose neighbours allow 3, and 3 came back). A host check of the requested masks, today's check of
  minimal ranks, is what says so.
- **One edge at a time cannot move along the valid ranks of a closed T3.** With legs of size 1 the first core is a
  matrix, so `n_0 = r_1` on every valid rank tuple, and likewise `n_{d-1} = r_{d-1}`; the same tie appears beside any
  bond of rank 1. Counted on small cases (`experiments/e7_valid_ranks_connectivity.py`): 61 components under
  one-coordinate steps for order 4 with ranks up to 5; 10 when a tied pair moves as one; 1 when any set of coordinates
  may change by one. The library's rule with `max_grow=1` shows it: the end edges never grow. For the driver arc.
