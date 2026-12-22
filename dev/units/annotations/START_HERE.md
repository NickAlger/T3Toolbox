# U2, start here: what we are doing and why

Written for the next session, which was not there. **State (2026-12-22):** the uniform notation is built, all seven pieces of its
plan (`report_uniform_notation_2026-12-22.html`), and the old uniform form is gone from the language. **Next: back to the properties**,
below.

## The goal, in plain words

The library's arrays carry a great deal of type information that Python cannot say: which axis is a stack and which a rank, which
arrays share a rank, whether a thing is a vector or a covector, whether a frame is orthonormal, whether two tangents are at one
frame. Most of the library's worst bugs came from this information being implicit: silent wrong answers when two things that do not
belong together were combined. U2 makes it explicit in the signatures, truthfully, and lets the machine hold the code to it.

Two readers matter. **A person**: "a human mathematician who knows nothing about our library or conventions can look at the
function signature and see at a glance what is required" (the maintainer). **Later work**: signatures are the definitions that the
next arcs build on (boundary legs, the engine, padding), so a signature that says something false is worse than a long one.

A third purpose is protection against drift. Agents fixing a downstream bug have often added a requirement (minimal ranks, boundary
size 1) to functions that did not need it, and the maintainer has had to take them out many times. If a requirement can only be added
by changing a function's type, it is visible, deliberate and listable. `CLAUDE.md` ("Don't add preconditions or limitations...")
says this in words; the signatures are meant to make it structural. Keep this in mind while building: **the work must not itself add
requirements** (see "The trap" below).

## How we got here

1. The matcher (`match_types`, `t3toolbox/backend/base/type_patterns.py`) reads shapes from `Spec`s in the signatures. It came first.
2. The maintainer proposed that preconditions are implicit type information too, a small closed set, and belong in the type. The language
   was designed with him step by step. All decisions, with his words: `PRECONDITIONS_proposal.md`.
3. **Stage 1 is built and pushed** (`fa5a249a3`, CI green): `Spec(frame='F', point='X', properties='orthonormal frame, tied')`, the
   checker `safety.check_properties`, and `manifold.py` using them. Five hand-written checks went.
   `tests/test_check_properties.py` breaks 29 conditions on both layers and passed on the old code first.
4. He then asked how the matcher and the checker fit together. Answer, agreed: **the line between them is how a thing is decided, not
   what it says.** Structure (shapes, masks, ranks, legs) belongs to the matcher, in every mode, also under `jit`, also in the backend.
   Numbers belong to the second function, in safe mode, on the frontend; its name will be **`check_numerical_properties`**. Stage 1
   split them wrongly: `check_properties` also compares the structure of frames.
5. That needed the matcher to read masks, and he saw the deeper cause of years of trouble: **"I wonder if we are trying to force a type
   system from ragged upon uniform, even though the two types of objects naturally hold different type information."** He is right. The
   matcher accepted two uniform T3s of different ranks and different padding under the same letters: a uniform rank letter was checked
   against nothing, and `elm_shape='C+(n[i], N[i])'` was not even the array's shape.

## The idea of the uniform notation

An edge of a tensor network carries an index set. A ragged object gives it as a size. A uniform object gives it as a padded width and
a mask. "Same rank" becomes "same mask", sizes that add become masks joined (`⊕`), sizes that multiply become a Kronecker product of
masks (`⊗`, whose order matters). Counting the real slots of a mask gives back the size, so **the uniform type is the richer one and
the ragged type is its image**, which also gives a test: count a uniform signature and compare it with its ragged twin's.

    Spec(name='tt_supercore',       shape='(d,)+C+(r, n, r)',  real='(mr[i], mn[i], mr[i+1])')     # the array's real shape; which
    Spec(name='masks.tt_edge_mask', tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')           # mask is on each axis

- `n`, `r` with no index are padded widths. `N[i]` in `real=` means the first `N[i]` slots. No `len=` on supercores.
- A mask's name is `m` and the letter its rank has on the ragged layer: `mn`, `mnA`, `mn_other`, `mrL`, `mm` and `mq` for new ranks.
- One name is one pattern, slot by slot. `r[i]` and `r[i+1]` are different bonds. A mask over `C` serves an array over `K+C`.
- Functions of either layer's bare arrays (`RaggedOrUniform`, 190 lines) see no masks and keep the old notation.
- Six real signatures both ways: `uniform_notation_draft_2026-12-21.html`.

## What to do next: the properties

In this order (`PRECONDITIONS_proposal.md` has the decisions, with his words):

1. **Structure moves into the matcher.** The structural half of "the same frame" and of "tied" (shapes, masks, ranks) is now read by the
   notation; what `safety.check_properties` still compares of it goes. The function is renamed `check_numerical_properties` and keeps only
   the numbers: safe mode, frontend.
2. **`minimal ranks`**, read from shapes or masks, checked in every mode. `base` may not import `algebra`
   (`tests/test_import_graph.py`), and `ranks.compute_minimal_ranks` is there.
3. **`prefix masks`** (agreed 2026-12-22): the real slots of every mask come first. Structural, mostly stated of returns, also
   `prefix masks if x`. The measured table of which functions return it is in the proposal. One input needs it, a private sweep of the
   shared T3-SVD.
4. **Stage 2**: the suite checks what the returns state; a static check that fails only on a contradiction; a committed list of the
   preconditions and limitations; `limitations=`, with the optimizers. `sizes=` stays postponed.

Also: the `@overload` stubs of `transport` name classes alone; look at them again with step 1.

## Rulings on padding, made while building

- **One padding for each kind of edge within one object** (`rL`, `rR`, `nD`, `nU`, `N` are different kinds and are never compared with
  each other). Two objects may be padded differently wherever the function works that way. Parts of one object padded differently for one
  kind of edge are refused, also as raw arrays.
- "Generally we want to be as permissive as possible with whatever padding the user wants." The widths
  `ut3_orthogonal_representations` returns describe its output; they are not asked of a frame.
- **The trap**: a shared letter is now a requirement. Before giving two arguments one letter, ask whether the function is wrong when
  they differ; if not, give them two (`N_other`, `nZ`).

## Tools, in `tools/` (run with `PYTHONPATH=$PWD`)

| File | Does |
|---|---|
| `dump_patterns.py OUT.json` | every pattern the matcher reads, 1,350 functions: dump before and after a change to the matcher and compare |
| `width_and_mask_recorder.py` | the measurement: `MASKWATCH=folder T3TOOLBOX_TYPE_TEST_MODE=folder2 PYTHONPATH=$PWD:$PWD/tests:<this folder> pytest -p width_and_mask_recorder ...`; about 30 minutes for the 70 uniform files at `-n 4` |
| `summarize_recorder.py` | reads that folder (`MASKWATCH`) |
| `shared_letters.py` | the 207 functions with two uniform arguments under shared letters |
| `count_lines.py` | lines to convert, by kind and file |
| `time_calls.py`, `time_mask_keys.py` | time of `inner`, `riesz`, `retract`; cost of reading masks |

## Working with him on this

- He decides language and notation, one point at a time, from real signatures shown to him. He wants the language small and is
  wary of additions; he accepts one when shown how much it replaces. Before proposing a field, ask whether what exists can say it (`ranks=` and
  `stacks=` were dropped for that reason). `sizes=` is agreed as an idea and postponed: "keep it simple for this first version".
- Long signature lines are accepted; hidden information is not. "If the system is blocking us from providing known type information because
  of other type information that is unknown, that is a problem."
- Evidence settles things here. Several claims, his and mine, were wrong until run: `MANIFOLD.retract` needs no orthonormal frame, the
  shared one does (up to 7 % off without); `retract` returns minimal ranks only if the point has them; "no function returns the same count in
  another pattern under one letter" (two do).
- Search every caller, in `fitting.py` too, before removing a private helper of `manifold.py`.
- After changing the matcher or a signature, run the tests with test mode on as well (`T3TOOLBOX_TYPE_TEST_MODE=folder`, then
  `python tools/signature_comments.py check-findings folder`): CI's last step does, and the local gate does not. Run the how-do-I guard
  (`docs/howdoi/check_howdoi.py`) on pages that quote a changed message.

## Open and recorded elsewhere, so not to be lost

U9 `inner` with a different environment for each T3, which should shape the graded messages. U15 the unchecked
companion (`shared_data=`), and a false refusal of tied vectors when every Tucker rank equals its mode size. U13 complex cores: closed, no guarantee.
U12 the optimizers could reuse the retraction's orthogonality.
