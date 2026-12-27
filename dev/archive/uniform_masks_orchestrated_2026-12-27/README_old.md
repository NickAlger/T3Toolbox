# U25. The uniform layer with masks as data

**Purpose.** A uniform T3 is supercores given meaning by masks. The supercores hold the data and the shape of the
tensor; the masks say which rank slots are in use and are ordinary data that jax may trace; no object holds both, and
the caller supplies the masks late, as it supplies an environment. The backend computes on what it is given. The
frontend's functions take the masks wherever masking is meaningful. One consequence among several: a change of ranks at
fixed widths compiles nothing, so rank continuation in small steps becomes practical.

**Kind of session.** Eight steps. Step 7 changes the interface and starts with the maintainer; steps 3 to 6 are plan,
then build; step 8 is writer and critic, then him. **Size:** large. **Depends on:** nothing. **Waiting on it:** the
rank-continuation driver (a later arc); the how-do-I pages on uniform objects (U21); U22. **Touches:** U15 (shared paths
stay on concrete masks until it says what "tied" promises).

## Read, in this order

| File | What it is |
|---|---|
| `STATEMENT.md` | The meaning: seven principles, three pictures, and what follows from them in each layer. Short; read all of it. |
| `PLAN.html` | The direction: what is being built, the forms, who does what, the eight steps, where step 3 stands, the open issues. |
| `BUILD.md` | How a piece is built (the playbook, the standing part of a brief), where the build stands, the next action. Keep it current. |
| `steps/S3.md` ... `S8.md` | Each remaining step: what changes function by function, its cut into pieces, its tests, its traps, its questions. |
| `reports/` | For the maintainer: what steps 1 and 2 built (`STEP1.html`, `STEP2.html`); the count behind the frontend's rule (`MASK_THEN_CALL.html`); the audit of steps 1 to 3 against the plan (`AUDIT.html`, with `AUDIT.md` behind it). |

## Evidence, taken before the design settled

Read these for facts and arithmetic, not for direction: each predates the shape moving onto the supercores, and some
predate other changes.

| Folder | What it is |
|---|---|
| `proto/` | Working prototypes of the pieces with a design of their own, outside the library, on its kernels; `RESULTS*.md` beside them. |
| `experiments/` | The measurements behind the design (`e1` to `e7`), each with its output. |
| `census/` | Every backend function that touches a mask (B1, B2); the optimization layer and the engine (C); every frontend method (A, A2); functions of several operands and where "mask, then call" loses a refusal (D). |

## Not to be planned from

`obsolete/` holds the plan as it stood before it was rewritten on 2026-12-26: the earlier statement, plan, build log and
step pages, and the design discussion of 2026-12-25. They contain decisions that were later reversed. Consult them to
learn why something was built as it was, never to learn what to build.

## The steps

| Step | What | State |
|---|---|---|
| 1 | Widths never chosen from the values of a mask | done (`reports/STEP1.html`) |
| 2 | Boundary legs: the environment model on today's classes | done (`reports/STEP2.html`) |
| 3 | The backend's functions of the supercores | in progress (`PLAN.html`, section 5; `BUILD.md`, "Next action") |
| 4 | Masks as data in the functions that take them | not started |
| 5 | The optimization layer | not started |
| 6 | Rank continuation | not started |
| 7 | The frontend: plain classes and a family of functions | not started |
| 8 | Documentation and closing | not started |
