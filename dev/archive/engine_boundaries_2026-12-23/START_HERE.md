# U9: where it stands, and the plan the maintainer set

_Written 2026-12-23, before a planned compaction. Replace or remove it when the unit is archived._

## The plan, in his words

"I want to finish out U9 (deal with the smaller questions), then close out U8 and U9 and move them to the archive. Then I want to merge the matcher-arc branch into the graded-messages branch. After that I think we call it good for today."

| Step | How far |
|---|---|
| 0. The full run on `BoundaryMessage` (last code commit before this page), then push | **running when this was written.** Not pushed: `matcher-arc` is ahead of its remote. If it fails: fix, rerun what failed, push, watch CI |
| 1. The smaller questions of U9 | below; none discussed with him yet |
| 2. Close U8 (with U14) and U9, archive them | below |
| 3. Merge `matcher-arc` into `graded-messages` | below. `main` is not touched |

## What is built (all of it agreed with him)

U8: sums share the legs; objects keep them; `'open'`; the geometry has no boundary arguments. U9: `incoming_left=` / `incoming_right=` in the sampling functions, `'outgoing_left'` / `'outgoing_right'` from the engine, `BoundaryMessage(plain, dot, tilde, tilde_dot)`
(a class, by his wish, "not a pattern for the rest of the library"); one entry per site in the chains (`nu[i]` is the old `nu[i+1]`); `inner` takes a matrix at a leg; the lift's orthonormal frame is a limitation, `tangential_curvature` states its own.
**Start from the polynomial when talking to him about messages** (`README.md` here, "The basis of the design").

## Step 1: the smaller questions of U9

The items of `README.md` not yet done. The column on the right is a first lean of mine, not discussed: check the code before proposing, and bring him few questions, each standing on its own.

| Item | Question | First lean |
|---|---|---|
| 3, 4 | Should the engine take only a frame, with corewise callers converting `(B, G)` to `(B, G, G, G)`; and `t3_corewise_frame`. His point: do environments mean something different on the two? | They do not: the framework report (part 3) and the build show one meaning, the two legs having one size. So the reason for changing is gone; keep the short form (option C) |
| 5 | A uniform `G_dot` at two padded widths; "the padded layout is part of the type" (his lean) | find why the uniform lift makes the wider layout; if the cause is local, fix it now, else a unit of its own |
| 6 | Two weaker messages from the merged entry rows | look, restore if cheap |
| 7 | T8, held values as a class or a dict | settled in practice: `HeldVariables` is a class, and he used it as the model for `BoundaryMessage`. Confirm and close |
| 8 | The exact Hessian on the manifold by pieces | low priority; written in `README.md` here; park |
| 9 | Smaller engine efficiencies | move to U6 and U10. One is done: the last step of a sweep runs only when its outgoing end is read |
| 10 | The soft spots (`carried_over.md`) | sort: most belong to U2 (done), U6, U10, or are answered |
| 12 | How the type language writes a leg of size 1 | ask or close; `dev/archive/annotations_2026-12-22/PRECONDITIONS_proposal.md` |
| 2 | Open legs as sample axes or as a letter | waits for U6's measurements: move the item and `IDEA_open_leg_leaves_for_part2.md` to U6 or U10. The messages do not touch the step strings |
| small | a tangent's `to_dense` can read `(K, r)` as `C + (r,)`; the sampling boundary error could suggest `np.broadcast_to`; overloaded methods show no properties on their web pages; `SAMPLING_LEFT_BOUNDARY` in `sampling_types.py` keeps its old name | decide each in a line |

His answers already given, for the record: no driver that runs the exchange was asked for; a combined `g` and `J^T J p` with a tilde refuses, "Ok for now"; the metric-free exact Hessian and the data-metric Hessian are parked (`dev/parked/README.md`).

## Step 2: closing and archiving

- **U8's own leftovers**: the items table in `../boundary_conventions/README.md` (3 to 6 and on). Most are settled by the build; go through them once and say of each: done, moved, or dropped with his word.
- **U14** (`../degenerate_chains/README.md`, rank 0, `d = 1`, non-minimal points) was to go with U8. Its six items have not been gone through. Item 4's `from_canonical` part is done. **Ask him** whether it closes with U8 or stays a unit.
- Archiving: `git mv` the folders to `dev/archive/<name>_2026-12-23/` with an `ARCHIVED.md`, as `dev/archive/annotations_2026-12-22/` has it. Then fix the links: `git grep -l "units/boundary_conventions\|units/engine_boundaries\|units/degenerate_chains"`
  (about 30 files, most of them `carried_over.md` notes of other units, `dev/HANDOFF.md`, `dev/parked/README.md`; archived pages may keep theirs). `docs/` has no link to them. Units that wait on U9 in `dev/HANDOFF.md`: U11, a part of U10.
- `dev/HANDOFF.md`: the state and the table.

## Step 3: the merge

On 2026-12-23 `graded-messages` had nothing that `matcher-arc` lacks (0 behind, 376 ahead), so it is a fast-forward: `git checkout graded-messages && git merge --ff-only matcher-arc && git push`. Check that again first. Draft pull request #26 is from
`graded-messages` (to `main`, for CI), so the push starts CI there; it stays a draft, and nothing merges to `main`. He asked for the merge; ask before deleting `matcher-arc`.
