# U27. What it means for two objects to be equal

Noted 2026-12-28, not started. A small unit: list every sense in which the library calls two objects equal or close, sort them into a few kinds, and give each kind one name, used the same way everywhere.

## Why

`allclose` answers different questions for different classes, and a user has to read the docstring to know which. The question came up when the core-space vectors of `t3toolbox.uniform` got theirs: should it compare the arrays, the vectors, or the
tensors they stand for? Each is reasonable, and they disagree.

## What the library does today

| Call | Two are equal if | Kind |
|---|---|---|
| `allclose` of a T3 | their tensors are close; the cores may differ | the represented object |
| `allclose` of a tangent vector | they are the same vector: gauged first, so other coordinates of it are close. At one frame, which must be orthonormal | the represented object |
| `allclose` of a cotangent vector | they are the same functional: their Riesz images are close. Same needs | the represented object |
| `allclose` of a vector or covector of the core space | the norm of the difference of the entries is small | the represented object, which here *is* the arrays |
| `allclose` of a frame | the cores are close, entry by entry; two frames of one point are different | the stored numbers, with a tolerance |
| `allclose` of a base point | frames and centers are close; whether two are the same *point* is asked of their T3s | the stored numbers, with a tolerance |
| `allclose` of weights (experimental) | the weight arrays are close | the arrays |
| `corewise_equal` | the stored bits are equal, of a uniform object on the real slots; T3s, packed vectors, weights | the stored numbers, exactly |
| `safety.frames_equal` | the cores are equal up to rounding, or are the same object: "may these two be combined?" | a precondition check |
| `==` of a T3, a frame, a vector | refused, with the names of the comparisons | |
| `==` of masks, geometries, settings | equal by value, since they are keys of compiled programs | identity as a key |

In `t3toolbox.uniform` these are functions, named by class: `allclose`, `frame_allclose`, `base_point_allclose`, `tangent_allclose`, `cotangent_allclose`, `corewise_allclose`. The last sounds like `corewise_equal`, and is not a tolerant version of it.

## Things to think with

- **An example to test any proposal on.** Two core-space vectors `u` and `v = u + w`, with `w` a motion of the cores that leaves the tensor in place to first order (a bond scaled up on one side and down on the other). Their arrays differ by 82%, their
  tensors (`pushforward`) by rounding, and the points `x + u`, `x + v` completely. Are they equal? As vectors of the core space, no. It is in the docstring of `ut3.corewise_allclose`.
- **"The represented object" needs a word on what represents what.** A core-space vector represents itself; its tensor is the image under a map that is not one to one. A frame represents a subspace, but the library treats two frames of one
  subspace as different, on purpose: coordinates at them cannot be combined.
- **Frames that are not orthonormal are supported, and `tangent_allclose` refuses them**, on both layers, since it compares gauged coordinates. The question has an answer there too: the norm of the tensor of `u - v`. So this is a need of the implementation and not of the
  mathematics.
- Closely related and settled: tolerances and what they are relative to, in `dev/archive/numerical_checks_2026-12-22/`; the user's page is `docs/numerical_contracts.md`, and the glossary has "equality is explicit".

## What would come out of it

A table of the kinds, in the docs; one name for each; a list of what to rename; and for each class, which kinds it offers.
