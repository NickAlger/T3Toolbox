NOT YET

# K3 part A: review of the texts, round 1

Third K3 reviewer (Claude), 2026-12-01, on `k3-wip` at `c6be9169` (library identical to `569baaa6`). Read against
`K3_DESIGN_NOTE.md` revision 2, `k3/prose_edits.md` revision 2, `K3_partA_PLAN.md` and decisions 84 to 102. The
uncommitted `tests/` changes are part T's and were not reviewed.

**The prototype.** `git archive HEAD` copy, then `k3/proto_edit.py`, `k3/proto_edit_r1.py` and `k3/protoA.py`, in
`scratchpad/k3_reviewer3/proto/`; `base/` is the same archive untouched, and `v265/` is `git archive v2026.5.0`.

No blocking finding. Seven should-fix findings (S1 to S7), three of them for the orchestrator (S4, S5, S6). The
texts are otherwise accurate: every claim I checked held on the prototype.

## 1. What I ran, and what held

- **The doctests.** `k3/partA_rundocs.py k3/partA_doctests_draft.txt` on the prototype: 10 blocks, **133** examples
  (the author wrote 132), 0 failed. Every `>>>` line of prose §5 is in the draft that was run, apart from the page's
  line (§6). For each command in both files, the prose's pasted output matches the draft's.
- **`x.entries`' text** (§1), checked against `x.to_dense()[idx]`:
  - True for these, all equal: a tuple of ints, a tuple of arrays, `np.nonzero`'s tuple, a namedtuple, `W = ()`,
    `W = (0,)`, numpy integer scalars, 0-d arrays, jax members, mixed numpy and jax members, negative indices.
  - A list is not numpy's index: `T[[3, 1, 2]]` has shape `(3, 5, 6)`. The text says so.
  - For a stacked `x`, `dense_entries(x.to_dense(), idx)` equals `x.entries(idx)`; the text restricts its claim to
    an unstacked `x`.
  - The first design review's objection (the claim false for a list and for a stack) is answered.
- **The refusal table.** My attack (`k3/reviewer_tools/r3_attack.py`; output in scratch `attack_proto.txt`):
  - Nine containers through the six index paths (`str`, `set`, `dict`, `int`, `None`, a generator, a jax array, a 0-d
    array, `range`): each refused with a `TypeError` and the row's words (C3, E1, A1).
  - Eight member cases through five paths: as §0 says, apart from S2.
  - The order of faults is container, then count, then members.
  - `r2_partA.py --jax` on the prototype gives 188 ok and 11 failed. Seven failures are the prototype's placeholders
    (A2, A3, K1; C1's `<d>`). One is the tool's own expectation (K2 through the batch meets `check_apply_data` first).
    Two are the batch counting `d - 1` and `d + 1` members, which is the design (§3.13). One is S2.
- **P1, measured.** I added A7 and A8 to a copy of the prototype and ran part T's current
  `tests/test_sampling_definitions.py` in full on both copies:
  - with them: 5 failed, 72 passed, 5,836 subtests;
  - without them: green.
  - All five are refusal subtests whose type turns from `ValueError` to `TypeError` (§2, P1). Nothing in the suite
    relies on the reference accepting a mode-leading array. Every probe `y` the tests build is a list (`Problem.blocks`).
- **§3.12.**
  - Against `k3/released_rows_A_records.txt`: every row agrees.
  - My run on `v2026.5.0` and on the prototype (`x.entries`: a list of ints, a tuple, a nested list, a list or tuple
    of arrays, a `(d,)+W` array, a jax array, a `(d,)` array): the rows hold. The arrays are refused with C3's words;
    every sequence gives 2026.5.0's numbers.
  - Nothing is silently reinterpreted on a released path. One released *document* shows the refused form (S1).
- **The scan (§5.15).**
  - My grep for the deleted names finds §5.15's sites and no others in `t3toolbox/`, `docs/` and `examples/`.
  - A wider grep (texts that call the index `(d,)+W` or pass an array to `entries`) finds `README.md:74` (S1) and
    `sampling_variables.py:1077` (M8).
- **The plan.** The order (callers first, refusers last) is sound and each step is importable:
  - the new import edges (`sampling_steps`, `entries` -> `packing`) close no cycle;
  - every new test has an oracle independent of the code under test;
  - K4's items (`_as_index`, `jit` on `ux.entries`) and K5's (the engine's remaining refusals, §3.7) are named.
  - Corrections: M11 and M12.

## 2. Findings

### Should fix

**S1. `README.md:74` shows the call form K3 refuses.** `e = x.entries(np.array([3, 1, 2]))    # one entry` is in the
README's quick tour, which is also the PyPI page (`pyproject.toml:29`, `readme = "README.md"`). After K3 it is C3's
`TypeError`. It is not in prose §6, and no CI step runs the README. §5.15's grep covered `README*` for the deleted names
only. *Resolve:* add it to §6, `x.entries((3, 1, 2))` as `getting_started.rst:57`. Add `README.md` to the build's
scan of array indices.

**S2. Row R3 cannot occur on four of its five paths.** §3.4 and §3.5 convert each member with `xnp.asarray` *before*
the reader. A member numpy cannot read as one array (an uneven nested list) therefore never reaches `_index_member`,
and the user gets numpy's own message:
- `t3_entries(x.data, ([[1, 2], [3]], [0, 0], [0, 0]))` raises `ValueError: setting an array element with a
  sequence. The requested array has an inhomogeneous shape after 1 dimensions...`;
- the same through `tv_entries`, `dense_entries` and `sdef.z`;
- `r2_partA.py` A-R3 fails for the same reason;
- `x.entries` gives R3's words, because `check_index` reads before anything converts.

§0 lists R3 with the prefixes `sampling_variables: `, `index_to_one_hot: `, `dense_entries: ` and
`t3_entries_ambient_transpose: `, and with the designed order none of those messages can be raised. The type is
right; the words and the "one reader" claim (D13) are not.

*Resolve:* on each path, read with `_require_index_members` first, then convert. The reader already reads a non-array
member with the module of its leaves (B3), so this costs one extra read of a list member. Then correct §3.4's and
§3.5's order. For the reference (D2), either the same order or a sentence saying its own lines leave this case to
numpy. Add a test row: R3 through `t3_entries` and through `dense_entries`.

**S3. The signature texts are not written in full where they no longer fit.** Comments are content, and the texts were
to be complete before the build.
- **Line length.** Prose §3 gives every index line the comment `# index^d: len=d, elm_shape=W, int; a member may be
  an int or a list`. It says the lines "keep their column" and are "checked within 120 columns in the build"; both
  cannot hold. Measured, at the current comment column:

  | lines | length |
  |---|---|
  | `entries.py:38`, `:91`, `:117`, `:159`, `:198`, `:240` | 142 |
  | `tucker_tensor_train.py:3934`, `:4043`, `:4124`, `:4199`; `manifold.py:959` | 127 |

- **`_check_stacks` (§5.1(d)).** `        sample:   typ.Union[typ.Sequence[NDArray], NDArray],` is 60 characters, and
  the group's comment column is 60. The line cannot keep the column, and the prose does not say what it does
  instead.
- **The engine's `sample` (§3).** The continuation lines sit at the old column (61), not under the new first comment.
  The signature's own `block_weight` and `Vc` align their continuations under their comment.

*Resolve:* write each wrapped or regrouped signature out in the prose, for example a second comment line
`#   a member may be an int or a list`.

**S4 (for the orchestrator). D5 opens a silent wrong answer: a bool packed index in a uniform entries fit.**
`_is_packed` now marks an entries batch with an array index as packed, so `prepare_batch` no longer calls its `check`.
The uniform engine checks no dtype (`_uniform_index` checks only the range), and it reads a bool `(d,)+W` array as
0 and 1.

`LeastSquaresBatch('entries', (), bool_index, y)` with `prepare_batch(b, ux)`, then `LeastSquaresOracle().query`:

| tree | result |
|---|---|
| base | `ValueError: index must be an integer array; got dtype bool` (the old `check_sample`) |
| prototype | `f = 150.047`, silently |

The backend `ut3_entries(ux.data, bool_index)` already reads bools as integers on this branch; it was an `IndexError`
in 2026.5.0. Not released (the batch is new on the branch), but K3 adds the frontend route to it. A float index is
loud on both trees (numpy's `IndexError`), and a `y` of the wrong `W` is caught by the engine.

*Recommended:* `_uniform_index` refuses an index whose dtype is not an integer or is bool, with R1's words. It reads
only the dtype, so it works under `jit`, and it carries out decision 95(a) ("the engine refuses a bool") on both
layouts. The other way is for D5 to keep checking a packed entries index with `check_index(unpack_index(index),
shape)`. Add the row to the plan's tests.

**S5 (for the orchestrator). The ragged index is annotated two ways.** The public signatures (`x.entries` and the
frontend's other entries methods, `t3_entries` and the backend faces, `dense_entries`, `index_to_one_hot`) take
`Sequence[NDArray]`, with "a member may be an int or a list" in the comment. The private reader
`_require_index_members` gets "the members' exact type", `typ.Sequence[typ.Union[NDArray, int, typ.Sequence]]`. Even
that type is not exact: numpy integer scalars are accepted and are not `int` (`numbers.Integral` covers them).

Decision 92 names this case: "the ragged entries index, whose members may be ints or lists, gets its own true type
and not a near one", taken by the slice that rewrites each signature (K3 here). K2's `pack_index` has
`typ.Sequence[NDArray]`.

*Recommended:* one type everywhere K3 writes the ragged index, the exact one,
`typ.Sequence[typ.Union[NDArray, numbers.Integral, typ.Sequence]]` (written out, no alias), with `pack_index` brought
in line. Or, if the orchestrator prefers the short annotation, `Sequence[NDArray]` everywhere, the private reader
included. Not both. The batch's `sample` (D9) has the same question.

**S6 (for the orchestrator). D20: one paragraph per module does not reach a function's page.** `docs/conf.py:48` sets
`autoapi_own_page_level = 'method'`, so `t3_probe`, `t3_entries` and the others each render on their own page, without
the module docstring. A user reading `t3_entries`' page meets the uniform refusal only at run time; the message does
name the twin.

*Recommended:* the module paragraph as designed, plus a `See Also` entry naming the twin in each of the 18 faces. That
is a name, not a paragraph, so it does not drift: the faces test derives the twin the same way and can check it. If
that is judged too much, keep D20 and record that the runtime message is the documentation.

**S7. Two docstrings name design rows.** `_require_index_members` says "at least one member (row R0)" (§5.4(c)), and
`_W` says "is a ``TypeError`` (row B0)" (§5.7(d)). A docstring describes the tree, not the design's tables.
*Resolve:* delete the two parentheses.

### Minor

- **M1.** One rule, three wordings of the count:
  - E3 and D3: "one member per mode, d = <d>";
  - A6: "len(shape) = <d>";
  - A4: "one member per mode, <d>".

  A4 counts against `len(shape)`, as A6 does: use A6's words.
- **M2.** E3 and D3 state `d`'s value. E1 and E2 write "d arrays", though the engine knows `d` there; C3 writes the
  number.
- **M3.** §5.5(a) says the index ("a tuple or a list") is "the object `np.nonzero` returns and `dense[index]` reads".
  That is true of a tuple only, as §1 itself says. §5.3(e)'s "numpy's multi-index, a tuple or a list" has the same
  slip, more mildly.
- **M4.** §5.5(a): "Every `t3_*` and `tv_*` function here … given a uniform point or frame it raises … naming its
  twin". `t3_entries_ambient_transpose` has no point and no twin (`ut3_sampling` has no ambient transpose). Write
  "every function here that takes a point or a frame".
- **M5.** §5.3(e): "jax when a member is a jax array (a traced one included)". A list of traced scalars is not a jax
  array, but it is read by `jnp`. `pack_index`'s new wording (§5.4(e)) is right: "is or holds".
- **M6.** §5.1(a) and (h) say that on the uniform layout the index "is one array `(d,)+W`". The uniform engine takes
  a tuple too: `ut3_entries(ux.data, ([3, 0], [1, 4], [2, 5]))` equals `T[idx]`, measured. Say it as the input jets'
  sentence does ("may come ragged (packed here) or packed"). No slice may be named, so "until K5" is not an option.
- **M7.** §5.1(b): "One array there is refused … since a packed array has lost the mode sizes". That is the vectors'
  reason. An index has no edge, and it is refused because one array is not numpy's multi-index (no guessing).
- **M8.** `sampling_variables.py:1077`, `# the grid points, (d,) + W: no jets` in `_read_setting`, becomes false on the
  ragged layout and is not in the prose.
- **M9.** Note §10 contradicts itself on `_data_space_arrays.value`: "Left" in revision 2's paragraph, "Removed" in
  the list. Prose §5.1(e) keeps `typ.Any`.
- **M10.** E5's words name the engine's role, not the user's argument:
  - `x.probe_corewise_transpose(ww, packed_c)` and `T3Tangent.probe_transpose` say "the held Jp is a tuple or a
    list…";
  - `x.probe_corewise_hessian(ww, packed_c, …)` says "the held r…".

  The fix it names (`unpack_vectors`) is right. Adding "(the c of a transpose or a Hessian)" would make it readable
  alone.
- **M11.** The plan (§1, step 3) says "nothing is refused yet that today's library accepts". Step 3 makes the
  frontend call `check_index`, which refuses an array index (C3), and makes the batch's `check` refuse a packed
  probe `y` (C2). The run records what turns red, so only the sentence is wrong.
- **M12.** The plan's §2 compares the old-call-form test with `released_rows_A.py`'s records "bitwise". A test that
  pins recorded numbers runs on both CI legs; `TestTheTranslation` pins its numbers with a tolerance (to 9e-8 for adam).
  Keep bitwise for the battery (one environment), and use the precedent's tolerance in the test.
- **M13.** P1's message pair. A7 has the prefix "the dense reference: ", while A8 keeps "unchanged words" without it,
  in the same function. Pick one form.

## 3. The open points (decision 102 ruled them; my reading)

- **P1, yes.** Exactly five subtests change their exception type, in two methods:
  - `TestTheTwoWeights.test_a_weight_of_another_form_raises`: probe `'one per mode, (d,) + (1,) + …'` and probe
    `'a mode axis of 1'` (full weight as one array); apply and entries `'a tuple'`;
  - `test_data_of_another_form_raises`: probe `y='a mode axis of 1'`.

  The two "a mode axis of 1" rows lose their subject: one array is now refused for its container before its count is
  read. They become container rows, and the count rule stays covered by `'d - 1 arrays'`. The build should list them
  as EXPECT, not as weakened.
- **P2, yes.** `LeastSquaresBatch('probe' | 'apply' | 'entries', (), None, None).n_measurements` is 1 on the
  prototype for every kind, and so is the batch with a `dict` sample. B0 costs one branch.
- **P3, yes.** On the prototype, `jax.jit(packing.pack_index)([[0, 1], [1, 2], [2, 3]])` raises
  `TracerArrayConversionError`, while `jax.jit(index_to_one_hot)` on the same input runs, since protoA reads with
  `tree_contains_jax`. The fix brings `pack_index` to the same rule.
- **D21.** `dense_entries(x.to_dense(), idx)` and `x.entries(idx)` agree exactly when `len(idx)` is `x`'s `d`,
  stacked or not (measured with `C = (2,)`). With fewer members, `dense_entries` reads the leading modes as a stack and
  answers where `x.entries` refuses. That is the documented meaning, and the shapes differ, so an oracle test would
  notice. Agreed. It is worth one sentence in `dense_entries`' docstring.
- **D18, D19, D22, §3.13.** Agreed. The order (container, count, members, range) holds on every path of the prototype,
  apart from S2's conversion before the reader.

## 4. What resolves this round

S1 to S3 and S7 in the prose (and the note where it states the order, S2). Rulings on S4 to S6. The minors at the
author's discretion; M1, M3 and M6 are one line each.
