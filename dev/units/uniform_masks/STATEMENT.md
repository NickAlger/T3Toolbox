# The uniform layer with masks as data: the seven principles

Ideas to reason with, not a list of constraints to satisfy. Where one of them seems to force something big or strange, it is being read
past its purpose: stop and say so. Two refinements made with the maintainer since they were written: in the backend `shape` is an argument
of its own, given only to functions that read it; and so a backend function of two operands gets one shape, and only the frontend,
whose objects hold a shape each, can refuse a mismatch (principle 2).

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
