NOT YET: three should-fix findings (S1 to S3), nothing blocking. The design is right in substance: the split, the cores, the readers, the parts and the evidence hold up under my own tools.

# K6 design review, round 1

Reviewer (Claude), 2026-12-04, on `K6_DESIGN_NOTE.md` revision 0 and `k6/prose_edits.md`, at `533168b7`. My first look,
written before I saw the note: `k6/REVIEWER_PRENOTES.md`. I built the designer's prototypes myself on scratch copies
of `git archive 533168b7` (`proto_edit.py ROOT A`; `proto_edit.py ROOT A`, `proto_edit_R.py ROOT`,
`partT_pages_examples.py ROOT`) and ran my own tools against them as well as the designer's. I changed nothing in the
repository except this file.

## 1. What I checked, and what holds

- **Bitwise, by my own record** (`reviewer_tools/k6_today.py`, 658 rows, written before the note). I recorded
  `533168b7` with the old names and the part-A and part-R prototypes with the new ones (the plan's names, which the
  design keeps). **425 arrays paired old against new: 425 bitwise and dtype-equal, 0 differ**, on both A and R. The
  187 old arrays with no new partner belong to rows that are now refused. I read all 66 such rows. Each is a wrong
  input:
  - a packed array or a `PackedVectors` where the ragged form is due;
  - a tuple, a number, or a size-1 jet axis given to an apply face;
  - data missing a jet axis;
  - the entries converters, which have no successor.

  No legal input is refused.
- **The designer's battery**, rerun by me on my part-A copy: 5,620 cases, 0 differ, none raised. **Its refusal
  table**, rerun on my part-R copy: 136 of 136 rows pass.
- **The member** (`reviewer_tools/k6_member.py`). On R both library members return four elements, the fourth `None`
  when untimed. Their first three elements are **bitwise today's (196 of 196 arrays)**, both layers, timed and untimed,
  from an old point and from zero.
- **The scan.** My counts (`records_533168b7/scan_533168b7.txt`) equal the note's §2.1 cell by cell, once
  `test_jax_absent`'s subprocess lines are counted apart, as the note does:
  - tests: 11, 20, 16, 19, 27;
  - module doctests: 5, 3, 7, 3, 5;
  - examples: 15; page doctests: 2.
- **The dead copies: three, not one.** My prenotes were wrong: my filter read the wrong field. An `ast` walk of
  `sampling_steps.py` finds four nested `def`s:
  - `_with_K.placed` is a real closure (read twice);
  - `xi_dot_step` in `H_tilde_step` (`:303`), `eta_top_step` in `H_tilde_dot_step` (`:661`) and `xi_gather_step` in
    `H_readout_step` (`:807`) are never loaded, and their bodies (docstring aside) equal their module-level twins
    under `ast.dump`.

  Each sits at function-body level after the `if keep_W: return`, so it is executed on every call with
  `keep_W=False`. The note's D8 is right.
- **Today's verdicts.** The designer's table (§2.2) and my record agree wherever both tested the same input. The
  designer's probe case with a size-1 jet axis is one I did not run; my apply cases of that kind match its claims.
- **The released history of the member** (I had it wrong in my prenotes). In 2026.5.0 the member returned
  `(frame, movements)`, and `(frame, movements, seconds)` when timed (`git show v2026.5.0:.../geometry.py:376`).
  P16 added the centers. So every released custom member is already broken on this branch, and the note's §3.6 is
  right. P19's line ("takes `timing`, returns `(frame, centers, movements, seconds)`") covers both changes.

## 2. Findings

### Should fix

**S1. A member of the wrong arity passes the public `padded_start` silently, and `newton_cg` meets Python's unpack
error.**
- *Place:* note §3.4, D9; prose §0 "The geometry member"; R's `backend/optimizers.py` (`padded_start`,
  `_padded_start`, `_cone_reference`).
- *Evidence* (`scratchpad/k6_reviewer/member_arity.py` on my R copy):
  - A member that takes `timing` and returns 2026.5.0's `(frame, movements)`: `padded_start` **runs and returns two
    elements**; `newton_cg(padded_from=)` raises `ValueError: not enough values to unpack (expected 4, got 2)`.
  - A member returning P16's three: `padded_start` returns three, which looks normal, and `newton_cg` raises the same
    error with "got 3".
  - A member returning five would pass `padded_start` (`[:3]`) silently.
  - A `**kwargs` member that forwards to the public loop gets `fv_aligned_padded_frame() got an unexpected keyword
    argument 'timing'`: the words name the library's loop, not the member.

  Python's words name neither the member nor the protocol, and `padded_start` does not even fail. The note's premise,
  that "Python's words name the keyword and the count", holds for the keyword only.
- *Resolve:* one private helper that calls the member and checks its result is a 4-tuple, used by both call sites
  (`_padded_start`, so `padded_start` too, and `_cone_reference`). Otherwise it raises a `ValueError` naming the
  geometry's class and the protocol's four elements: `(frame, centers, movements, seconds)`, `seconds` `None` unless
  `timing`. That is one structural check of a tuple's length, free, honest, and stated in the protocol's own text.
  Add it to the refusal table with its words, a test with a two- and a three-element member, and a mutant (the check
  removed). The missing keyword stays Python's `TypeError`, as the note says: see O1.

**S2. `probe_rescale_coordinates` pairs `y` with `scales` (and the sample) by index without checking their counts. A
`y` missing a mode is divided by the wrong mode's scales silently. The frontend twin, whose purpose is the check, misses
it too.**
- *Place:* prose §0's closing lines ("the counts of `sample` against `y` (each is scaled on its own ...)"), note §3.2
  "Not checked", §3.3; prose §2 `probe_rescale_coordinates` and `fitting.probe_rescale_coordinates`.
- *Evidence:* on my R copy with a cubic tensor `(5, 5, 5)`, `probe_rescale_coordinates((), ww, y[1:], scales)` runs in
  both tiers and returns two modes, `y2[0] == y[1] / scales[0]`. My record's `y_short` rows run on R in both tiers at
  every jet shape.

  "Each is scaled on its own" is true of `rescale_direction`, where `y` and the sample never meet. It is false here:
  `y[i]` is divided by `scales[i]`, whose index it shares with `sample[i]`. A later batch would refuse a two-mode `y`
  against a three-mode sample, but with words about the batch, not about the call that misread it. And `y` given in
  the wrong order with equal widths is caught nowhere. This is G3's own case: "a silent misread on a coincidence of
  sizes".
- *Resolve:*
  - The backend probe face refuses `len(y) != len(sample)` with a `ValueError` (its own two per-mode arguments; this
    touches no `scales` doctrine, and the pinned test `test_the_backend_functions_do_not_check_scales` is about
    `scales` and stays). The frontend inherits it.
  - Cheaply, the frontend twin also checks each `y[i].shape[-1]` against the widths it already reads off the sample.
    Today a wrong edge gets numpy's broadcast error.
  - Prose §0's sentence is corrected; a row and a mutant are added.
  - **For the orchestrator only if the design prefers to leave the backend loose:** then at least the frontend twin
    must check it.

**S3. A page line that K6 makes false is not in the design.**
- *Place:* `docs/aligned_padded_frame.md:153-158`, unchanged on R. It reads "Both geometry members take
  `timing=False`; with `timing=True` they return a third element ... Under the uniform whole-loop jit ... the third
  element is `None`."
- *Evidence:* `diff` of the page between `533168b7` and R shows no change. After K6 the members return four elements
  always, the seconds the fourth, `None` unless timed. Since P16 it was already the fourth, not the third. The note
  says `docs/fitting_and_optimization.md:877` is "the one page line this makes false".
- *Resolve:* the paragraph's two sentences are rewritten in part R (prose §3), run on the prototype. The rule of
  earlier slices (definitional lines in the slice, narrative in P19) puts them in K6.

### Minor

- **m1. Public docstrings write `F+X+(Ni,)`, an axis group the reader may not have been told.** Today's text says
  `F+W+(Ni,)`. The converters define `X = W + C` in their Parameters; `probe_rescale_coordinates` and
  `probe_rescale_direction` (§2) write `elm_shape=F+X+(Ni,)` with no definition, and `docs/naming_conventions.md` has
  no `X`. *Resolve:* define `X` once in each of the two module docstrings, or write `W+C` (`F+W+(Ni,)` where the
  function takes no `C`).
- **m2. The apply faces' refusal of a `PackedVectors` sends the user to a function that refuses it too.** Rows J4 and
  C5 say "got a PackedVectors (for probe data, one array per mode, call probe_X)"; the probe twin then refuses the
  `PackedVectors` and names `.unpack()`. *Resolve:* for a `PackedVectors` the apply row names both: "call probe_X on
  its .unpack()".
- **m3. The `*_rescale_coordinates` docstrings do not say that `order` is read only to check `y`.** The arithmetic acts
  on the mode edge. The note's D3 says it; the docstrings should too (see O2).
- **m4. `t3_unscale_coordinates` given a uniform `x` still raises `ValueError: too many values to unpack (expected
  2)`** (my record, on R). D2 applies "no mixing" to the per-mode `scales` but not to the object.
  `ut3_unscale_coordinates` already refuses a ragged `x`, naming its twin. *Resolve:* the mirror check, one line,
  naming `ut3_unscale_coordinates` (or `.to_t3()` for a frontend user), with a row. **For the orchestrator:** it is
  outside the plan's K6 rows. I would take it (the same reasoning as D2, the same function).
- **m5. Not closable, recorded so nobody looks again: a sample with no jet axes, at a jet shape, has its `W` axis
  scaled as a jet axis** (`rescale_direction/o2/probe/sample_no_jet` runs on R). The function is not told `len(W)`,
  and `y` may carry `C`, so neither the ranks nor the axes can be compared. The design is right not to try. No row is
  needed.

## 3. The orchestrator's three points

**O1 (the member without `timing`).** I agree with the lean: give the return's length the library's own words (S1,
which also closes `padded_start`'s silent pass), and leave the missing keyword to Python.
- For a fixed-signature member, Python's words name the member and the keyword.
- Catching a `TypeError` around a user's member would hide errors raised inside it.
- Reading the signature is what K6 deletes.
- I found no cheap honest check for the keyword beyond that. The one weak case is the `**kwargs` forwarder, whose
  error names the inner loop. Its author wrote the forwarding, and the protocol's text says `timing` is passed always:
  enough.
- With S1 in, an author is told what to return the first time a wrong one comes back, which is the case most likely
  for a geometry written to 2026.5.0 (a two-element return).

**O2 (the refusals beyond the plan's one).** Accept all of them: each is the exception rule on a function K6 rewrites,
on unreleased code, and each closes a silent misread my record measured (a size-1 jet axis broadcast; an apply tuple
or a number read into the jet axes; an object-dtype result from a `PackedVectors`).

The designer's flagged choice, data of another jet shape refused by the rescalings, judged from the mathematics:
- **`rescale_direction` needs `order`.** The number of jet variables and which axes are the jet axes cannot be read
  off `F + W + (Ni,)` (plan §1.1, "No guessing"; the shapes of `F` and `W` are indistinguishable). Once the function is
  told the jet shape, data whose jet axes are not `F` are not data at that jet shape. Each factor depends only on its
  slot, so a truncated jet would be scaled consistently. But the engine, the batch and the metrics all refuse such
  data, so refusing them here names the mistake at the call that made it. Keep the refusal.
- **In `*_rescale_coordinates`, `order` is a pure declaration.** The change of coordinates acts on the mode edge and is
  indifferent to jets; `order` is read only to check `y`. By "derive, do not store" one could drop it. I would keep it
  for one signature across the preparation family (every one of these functions takes `order` first, so a user's
  pipeline reads the same) and for a free early check, provided the docstring says that is all it does (m3). A small
  call; dropping it would be a signature change the plan does not have, so it is yours if you prefer it.

**O3 (`apply_rescale_coordinates` keeps `y`).** As designed. I read the docstring for the invitation you name and found
none:
- the summary line says "the data do not change";
- the body says "the data are returned as given, the same object", and says why (a number per sample is the same in
  the new coordinates for the tensor in the new coordinates);
- the doctest prints `y2 is y`.

The apply face also earns its `y`: it is where probe data passed to the wrong face are caught (J4). One care: "the
same object" means a caller who writes into `y2` writes into `y`. The docstring's words already imply it; nothing to
change.

## 4. My prenotes' questions against the note

- **Q2 (structural checks by K1's readers):** taken. The container, `F` exactly by `_read_jet_axes`, and no-mode, with
  values on legal inputs bitwise (§1).
- **Q3 (counts):** declined by the design for all functions. I hold it for the probe coordinate rescaling only (S2),
  where the computation pairs the modes. In `rescale_direction` the designer is right.
- **Q8:** the `scales` half is taken (D2); the uniform-`x` half is m4.
- **The `zip` truncations:**
  - closed for the sample's and `scales`' containers;
  - **open** for a short `y` and a short sample in the probe coordinate rescaling (S2);
  - a short `scales` stays the checker's by the backend doctrine, with the frontend refusing it (my record:
    `fitting/*/scales_short` refused on R).
- **Examples and pages:** converting only the call lines in part T is the right minimum. The gate needs them, the
  outputs are unchanged (the designer's record; I did not rerun the examples), and the narrative stays with P17 and
  P19. The page helper's dict dispatch (prose §4) is the honest cost of G3 on kind-generic user code, and shows it.
- **"Bitwise against the function it replaces":** a battery kept as a record per part (D4). Once the old functions are
  gone, the values are pinned by the converted tests' oracles, which share no code with the library:
  - `exp(a s)` written out, `numpy.polynomial.polyder`, an interpolating polynomial of the dense outputs, and
    `math.factorial` slot by slot (converters);
  - `np.linalg.norm` block by block (norms);
  - the dense tensor at the new sample, or in the new coordinates (rescalings);
  - `apply_rescale_coordinates`' `is y`, and the dtype tests.

  The dense reference `sampling_definitions` has no role here (it defines sampling, not data preparation). This is
  enough; I would not keep a stored record of numbers as a test.

## 5. What I ran

- My `k6_today.py` record on R and on A, and `compare` against my `533168b7` record.
- `k6_member.py` on R.
- `member_arity.py` on R (S1), and a one-off check of the cubic tensor (S2).
- The designer's `refusals.py` on R and `battery.py inprocess` on A.
- An `ast` walk of `sampling_steps.py`.
- `diff` of the pages between `533168b7` and R; `grep`s for stale words on R.

No suite, nothing left running. Scratch copies: `scratchpad/k6_reviewer/{A,R}`.
