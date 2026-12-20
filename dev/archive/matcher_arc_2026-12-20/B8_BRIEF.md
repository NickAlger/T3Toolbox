# Stage B8: the engine's entry states and parses its types

_2026-12-19, by the orchestrator. Read first: `CLAUDE.md` ("Types in signatures"; the row on `sampling` in "Where code lives"; "Interpreters");
the module docstring of `backend/sampling/sampling_variables.py` (the declared graph, the base point, the shape table); `docs/boundary_legs.md` and
`docs/contributor/boundary_internals.md`; `docs/type_patterns.md`, `docs/contributor/signature_style.md`; then in `dev/validator/`: `PLAN.md`
sections 7 and 10 and the row B8 of its table, `WORKED_EXAMPLES.md` section 3 (`nu_step`: a body that is one `jet_contract`), `B6_BRIEF.md`
("Settled by the maintainer"), `B7_BRIEF.md`, `ANNOTATED_C_BRIEF.md` ("What is done to a file", "What holds it", "Working"). Models: the typed
entries `backend/sampling/probing.py`, `ut3_sampling.py` (how a sample, a value, the data and the boundary arguments are stated on each layer);
`backend/sampling/sampling_types.py`; the dense reference `backend/reference/sampling_definitions.py` (every variable's type, in annotations,
open legs included)._

## Goal

The last two files in the comment form, `backend/sampling/sampling_steps.py` and `sampling_variables.py`, state their types in annotations; and
the entry `sampling_variables`, with the public readers beside it (`frame_form`, `frame_shape`, `frame_stack_shape`, `frame_padded_width`,
`computed_names`), opens with a parse where the language can say what its hand-written readers check. The engine computes the same numbers.

## What is particular here

**The engine is generic by design** over the kind (probe, apply, entries), the layout (ragged, uniform), the object (a frame's four stores, a
point's two) and what is wanted. One signature therefore states alternatives where a typed entry states one case: an annotation with a labelled
`Union`, and the call picking by the kind and the layout it has read (`PLAN.md` section 7: "a record whose shapes depend on kind: labelled
alternatives; the function picks"). The reference's functions are the model of a kind-generic signature in annotations.

**The table is the declaration of the variables.** What a variable is (its form and shape at a setting) is stated once, by the engine's table
(`_SHAPES`, `_KIND_SHAPES`, `_shape`, `_expected`), and `held` is checked against it (`_check_held`, `_check_form`). That stays: the return
(`aligned with want`) and the held variables are typed by the table, in words in the signature. What this stage adds for them is one test: for
every public variable, the table's shape at a setting equals the reference's return annotation of that name evaluated at the same sizes (ragged,
no stack `C`, each kind, with open and closed legs). The reference now states the legs, so the two statements can be held to each other; if they
cannot be compared for a name, list it with the reason.

**A step does not parse** (`WORKED_EXAMPLES.md` section 3: its string is its parse; a step's name and space are declared by the rows of the graph
that call it). `sampling_steps.py` is restated in annotations with the content it has (the local names keep their axis suffixes, `mu_PWCa`); the
notation `min(F_in, F)` and `[K]` is left as it is (its cleanup is noted for after the arc).

**The boundary arguments are stated as they are** (`(r[0],) | C+(r[0],) | W+C+(r[0],)`, `'ones'`, `None`), with the patterns of
`sampling_types.py` where they fit. Their form will be rebuilt by the graded boundary messages (`dev/graded_boundary_messages/`): no redesign,
and nothing that closes, squashes or forces a leg.

## Parts, one implementer each, each committed before the next

| Part | What |
|---|---|
| **B8a** | `sampling_steps.py` in annotations (no parse). The private helpers of `sampling_variables.py` that only pass values along, in annotations. The test of the table against the reference. |
| **B8b** | The entry and the public readers parse; the hand-written readers go where a parse says the same; `_Setting` is filled from the parse's result. The last passages of the docs on the comment form are listed for the closing step (not removed here). |

## Weighing, for B8b

The readers to look at: `_read_setting`, `_read_K`, `_check_stacks`, `_check_data_space`, `_check_boundary`, `_require_ragged_engine_sample`,
`_require_uniform_engine_arguments`, `_bonds`, `_core_shapes`. For each: does a parse say all of it, part of it, or none? Replace what a parse
says in full with a message at least as good (the argument named as the caller wrote it, the axis, the fix: the engine's refusals name
`pack_vectors`, `pack_index`, `unpack_vectors`, the padded width; `probing._notes` holds the same sentences for the typed entries: one home for
them is the aim). Keep a reader whose rule the language does not state, and say which rule. Do not add a form to the language; if one seems
needed, stop and report it with the example.

- The entry is called by the typed entries (which have parsed already), by the oracles of `backend/optimization/fitting.py` at every step of a
  fit, and directly. Its cost matters eagerly and not under `jit`. Measure one engine call (ragged and uniform, probe with `Jp` and `JtJp_seed`
  wanted, eager) before and after; a call that parses twice what its caller parsed is a cost to report, not to hide by skipping the parse.
- `LeastSquaresOracle.query` calls `_require_ragged_engine_sample` and `_require_uniform_engine_arguments` for sums it computes without the
  engine: if those go, give the oracle the same refusal another way.
- `_require_layout` has no caller: remove it.
- The uniform boundary vector's real leg size is checked only here (`_check_boundary` with the real slots): keep that check.
- A known finding of test mode in chunked runs, `sampling_variables: block_weight and given disagree on the number of axes of F`: find its call and
  say whether the comment or the call is at fault.
- Masks are numpy boolean arrays; a traced value is not read; the parse's cache key tells traced from concrete arrays.
- About 490 assertions in the suite depend on message text (`tests/test_sampling_variables.py`, `test_engine_data_space.py`,
  `test_sampling_uniform.py`, `test_ragged_sequences.py`): where a message changes, re-pin to the names in it, and list the changed messages
  with before and after.

## Checks

As `ANNOTATED_C_BRIEF.md` ("What holds it"): the suite's nearest tests in pieces under two minutes in the foreground; an old-against-new replay of
recorded engine calls (harnesses in `/media/nick/Expansion/t3toolbox_work/b6a`, `b6b`): equal results on every call both accept, and a list of
what is newly refused or newly accepted, by the four classes of `B3_BRIEF.md` rule 1; `tools/check_signature_columns.py`; the docs build's page
of the module. The orchestrator runs the whole gate in test mode.

## Scratch

`/media/nick/Expansion/t3toolbox_work/<part>`: scratch files and copies only; that drive keeps no Unix permissions, so never a git worktree or a
commit there.
