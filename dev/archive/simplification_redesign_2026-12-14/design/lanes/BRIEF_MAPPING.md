# Brief: map one area of T3Toolbox onto a design (common to every mapping lane)

The maintainer of T3Toolbox (`/home/nick/repos/T3Toolbox`, branch `graded-messages`) and I have agreed a redesign of
how the library represents a point's frame, tangent vectors, cotangent vectors and geometries. The design is written
down. Your job is **not to design**: it is to apply the written design to one area of the code, member by member, and
to tell me where the design does not fit the code. I will assemble the lanes into a plan for the maintainer.

## Read first, in full

1. `/home/nick/repos/T3Toolbox/dev/simplification/design/SPEC.md`: the design. Rows marked (D) are the maintainer's
   decisions; rows marked (O) are mine.
2. `/home/nick/repos/T3Toolbox/dev/simplification/design_point_frame_tangent.md`: the record of the design session,
   with the facts checked and the reasons.
3. `/home/nick/repos/T3Toolbox/dev/simplification/survey2/BRIEF_ROUND2.md`, sections "What simple means here", "What
   the first round got wrong" and "Mathematical structure that must be preserved". These govern: no capability, option
   or generality is removed because nothing calls it; a member leaves only for one of the four reasons in SPEC section 9.
4. For facts about today's code: `/home/nick/repos/T3Toolbox/dev/simplification/survey2/R11_frames_tangents_geometry_inventory.md`.
5. The project guide `CLAUDE.md` at the repo root, sections Architecture and Code style.

## What to produce

Write your report in markdown to the file named in your lane brief.

1. **The mapping table: one row per function, method, property, class and module-level constant in your area**, private
   ones included. Columns:
   - `today`: its name and `file:line`;
   - `what it is`: one phrase, in terms of the mathematics or, if it is plumbing, what plumbing;
   - `fate`: one of: **same** (untouched) · **inside** (same name and signature, body changes) · **signature** (its
     arguments or return type change) · **moves** (to another class or module) · **renamed** · **merges** (into another,
     named) · **leaves** (with the SPEC section 9 reason) · **new** (does not exist today) · **undecided** (the SPEC does
     not say);
   - `under the design`: its new name, home and signature in the library's signature style (a typed one-liner is
     enough), or the replacement expression a user would write if it leaves;
   - `what changes`: a phrase on what in the body changes (for example "reads the last TT center from `centers` instead
     of `frame[2][-1]`", "the loop runs over `d − 1` cores", "drops the same-mask check: same frame covers it");
   - `callers`: who calls it in the library (`file:line`, or a count if many), so the reach of a change is visible.
     Do not use this column as an argument for removing anything.
   Use a script to list the members so that none is missed (the per-function table
   `/home/nick/repos/T3Toolbox/dev/simplification/survey/functions.csv` has every def with its line); then read each.
2. **Gaps and conflicts.** Every place where the SPEC does not decide something your area needs decided, contradicts
   itself, contradicts what the code must do (a jit compile key, a uniform mask, sharing, the exact Hessian, rank
   continuation at a degenerate point, the `W + K + C` order), or where applying it would lose a capability or break a
   contract. For each: where, what the problem is, and the options you see with your recommendation. **This section is
   the most valuable thing you write.** Be specific and do not smooth problems over.
3. **Indexing hazards.** The frame's left and right stores go from `d` cores to `d − 1`, with `L[e]` at site `e` and
   `R[e]` at site `e + 1`. List every place in your area that indexes a left or right store, slices one (`[:-1]`,
   `[1:]`, `[-1]`, `[0]`), zips one against a store of length `d`, or scans one, with `file:line`, what the index means
   there today, and what it must become. An off-by-one here is the maintainer's stated main worry.
4. **Size.** Roughly how many lines of library code change in your area, and which changes are mechanical and which
   need thought.

## Rules

- Read the code; do not rely on names or docstrings. Cite `file:line`.
- **Do not modify anything under `/home/nick/repos/T3Toolbox`.** No git operations that change state. Write only inside
  `/tmp/claude-1000/s/525195514197/scratchpad/design/`.
- Do not run the test suite. A snippet of a few seconds to confirm a fact is fine:
  `PYTHONPATH=/home/nick/repos/T3Toolbox /home/nick/miniconda3/envs/t3toolbox/bin/python -c "..."`.
- Plain words. Do not coin names beyond those in the SPEC; where a new name is needed, say so in "Gaps and conflicts"
  and offer candidates.
- Your final message to me: at most 400 words: the gaps and conflicts in a line each, the indexing hazards' count,
  and anything that surprised you.
