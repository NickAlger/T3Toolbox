# U25. The uniform layer with masks as data

**Purpose.** Separate the masks of the uniform layer from its arrays. A uniform T3 (and a frame, a tangent, a corewise
vector, a weight) becomes arrays and nothing else, a T3 in its own right; its masks are a second object, passed only to
the functions that need them, as ordinary data that jax may trace. With it go the special rules for boundary legs: a
chain is a segment in an environment the caller holds. One consequence among several: a change of ranks at fixed widths
compiles nothing, so rank continuation in small steps becomes practical.

**Kind of session.** Eight steps. Steps 1, 2 and 7 change what a user sees and start with the maintainer; steps 3 to 6
are plan, then build; step 8 is writer and critic, then him. **Size:** large (masks appear in 45 of the library's 70
files, 80 of 152 test files, 58 of 75 doc pages). **Depends on:** nothing. **Waiting on it:** the rank-continuation
driver (a later arc); the how-do-I pages on uniform objects (U21); U22. **Touches:** U15 (shared paths stay on concrete
masks until it says what "tied" promises).

## Read first

| File | What it is |
|---|---|
| `PLAN.html` | The plan, standing on its own: the meaning, the rules, the design of each piece, the eight steps, what is not yet shown. Read this. |
| `BUILD.md` | The playbook of the build and its log: how a piece is run, where each step stands, the decisions taken on the way, the next action. Read it second; keep it current. |
| `STATEMENT.md` | The six sentences, the maintainer's rulings with their firmness and his words, the rules that follow, the known catches. For whoever builds. |
| `steps/S1.md` ... `S8.md` | Each step: what it touches function by function, its tests, its traps. A first cut made with the plan; brought up to date against the code when the step starts. |
| `proto/` | Working prototypes of every piece, outside the library, on its kernels; `RESULTS*.md` beside them. Each check there becomes a test. |
| `census/` | Every backend function that touches a mask and how (B1, B2); the optimization layer and the engine (C); every frontend method and its new home (A, A2). Line numbers as of 2026-12-25. |
| `experiments/` | The measurements behind the plan (`e1` to `e7`), each with its output. |

## Where it stands

| Step | What | State |
|---|---|---|
| 1 | Widths never chosen from the values of a mask | done 2026-12-26 (`reports/STEP1.html`) |
| 2 | Legs: the environment model on today's layer | done 2026-12-26 (`reports/STEP2.html`) |
| 3 | Functions of the chain, without masks | not started |
| 4 | Masks as data in the functions that take them | not started |
| 5 | The optimization layer | not started |
| 6 | Rank continuation | not started |
| 7 | The frontend classes unbundled | not started |
| 8 | Documentation and closing | not started |

Planned on 2026-12-25 in one session with the maintainer, who approved the plan that day ("The plan is good, start step
1"). The build is on the branch `uniform-masks`; its state, piece by piece, is in `BUILD.md`.

## Records not to plan from

`history/`: the four pages by which the design was reached (the reconnaissance report, the statement's first form, the
specification's drafts, the design through the environment and continuation lenses). The plan supersedes them; where
they differ from it, they are out of date. In particular their rule "the leg is the first `r` slots" and their sum
function were withdrawn.

## Questions for the maintainer

None open. The six choices of the builder that he might have made differently are in `PLAN.html`, section 14.
