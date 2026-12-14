# K3 build notes: the design read by its builder

The K3 builder (an Opus 5.5 implementer, after the designer), 2026-12-01, on `graded-messages` at `a18b93fa` (library,
tests, examples and pages identical to `569baaa6`). Read against `K3_DESIGN_NOTE.md` revision 0 and
`k3/prose_edits.md` revision 0, before their first review round closes. Nothing under `t3toolbox/`, `tests/`, `docs/`
or `examples/` changed; no test suite run. Prototypes in scratch (deleted): `base` (`git archive HEAD`), `proto`
(`base` + `k3/proto_edit.py`) and `proto_d2` (`proto` with the engine keeping a ragged index as a tuple of members,
the design's D2, and `w_one_hot_step` taking the tuple). My attack script: `k3/builder_attack.py` (run with
`PYTHONPATH=<tree> python -B k3/builder_attack.py [--section A,...,F]`): 136 cases over sections A to F; on `proto_d2`,
127 as expected; the nine others are B1 (two rows), B2 (one) and six rows of what the prototype does not implement
(D7, D8, and the one-hot's member reader, which the note has; below).

**Traced.** `TuckerTensorTrain.entries` (`tucker_tensor_train.py:3458`) → `_as_index` → `jets.check_sample` →
`entries.t3_entries` → `sampling_variables` (`_closure_facts`, the entries `d` check `:1969`, `_read_setting` `:1077`,
`_check_stacks` `:1100`, the integer index `:2023`, `_run` / `_at_sites` `:1406-1450`) → `sampling_steps`'
`w_one_hot_step` (`:847`), the entries leaf (`:839`) and `V_scatter_step` (`:868`); `TuckerTensorTrain.probe`, `apply`,
the ambient transposes (`:3814`, `:3929`, through `_sample_shape`), `entries_ambient_transpose`; `__add__` at the
level of its call; `T3Tangent`'s six sampling methods (`manifold.py:747-977`); `UniformTuckerTensorTrain.entries` and
`UT3Tangent.entries` (`_as_index`, `_check_sample` `uniform_tucker_tensor_train.py:52`) → `ut3_sampling.ut3_entries` →
the engine's uniform path (`_uniform_index` `:1557`). Whole: `backend/packing.py`; `backend/fitting.py`'s batch
(`check`, `_w_axes`, `_W`, `take`, `_flat_gather`, the pytree registration) and `_y_metric_y_terms`;
`uniform_fitting.pack_batch`; `t3toolbox/fitting.py`'s `_is_packed` / `prepare_batch`; the translation
(`optimizers.py:193-292`); `entries.py` whole; `sampling_definitions._setting`; the test harnesses
`tests/_fits.py`, `tests/_derivative_data.py`.

## 1. Can it be built as written

Mostly yes: every library change of the note's §1 lands on today's tree, and the central claims hold on the prototype
(attack A, C to F): `x.entries(idx)` equals `x.to_dense()[idx]` and an index loop for tuples, lists, nested lists,
0-d arrays, numpy integers of several widths, negative indices, `np.nonzero`, `np.unravel_index`, `W = ()`, `(0,)`,
`(2, 3)`, `d = 1`, a stack `C`, and under `jax.jit` and `jax.grad`; every refusal at the frontend has the layer's type
(one array of any rank, a jax array, a generator, `None`: `TypeError`; a count, a float, bool or string member, members
of two shapes: `ValueError`; out of range on numpy: `IndexError`); the batch's `check`, `n_measurements` and `take`
agree on a tuple, a list, a list of lists and the packed index for `W` in `()`, `(4,)`, `(2, 3)`, `take` returns a
tuple, `take` ragged equals `take` packed, `pack_batch` packs a ragged index and keeps a packed one (`is`); uniform
entries fits run from a tuple, from a packed index (bitwise the same tensor), and through the translation from an
array, a nested list and a tuple (bitwise the same tensor on each layer), `entries_derivatives` too; each of the 18
ragged faces given a uniform object raises a `TypeError` naming its twin. **What does not fit, or is missing:**

- **B1 (blocking: a silent wrong answer the design creates). Under D2 nothing on the backend checks the members of an
  index against each other.** Today an index is one array, so its rows have one shape by construction; D2 keeps the
  members apart, and the engine reads `W` off `index[0]` and gathers each member separately. Measured on `proto_d2`:
  `t3_entries(x.data, (array([0,1,2]), array([1]), array([0,1,2])))` returns shape `(3,)` with mode 1 broadcast, no
  error, in either order of the shapes; the same for `t3_entries_corewise_transpose`. The note's own mutation table
  says so (§5.3: "a list with members of two shapes reaches the gather and broadcasts") and puts the only guard in the
  frontend's `check_index`; a backend user has none, against the engine's own rule (`_check_stacks`: every input has
  exactly the `W` of the first, "a size-1 axis would broadcast silently") and the plan ("no broadcasting between
  them"). **The same in the two dense functions**: `dense_entries` as designed (`T[(Ellipsis,) + tuple(index)]`)
  broadcasts members of two shapes, since numpy's fancy indexing does; it is the oracle many tests compare with. Fix:
  every ragged-layer function that takes an index reads its members with `packing._require_index_members` (integer
  dtype, one `W` exactly), the one statement K2 wrote: the engine (in `_check_stacks`, beside the `W` check of the
  probe and apply inputs: `d` short tuple comparisons, at trace time under jit), `dense_entries`, the dense reference,
  `t3_entries_ambient_transpose` and `index_to_one_hot` (the note already has it there). Mutation: drop the engine's
  member check; caught by a backend row with members `(3,)` and `(1,)`.
- **B2 (should fix: decision 95, put to K3's design, absent from the note).** (a) A bool member. Today and in 2026.5.0
  `(True, 0, 1)` is read as 1 (the whole index is one integer array). Under D2 the member stays a bool 0-d array and
  numpy reads it as a mask: on `proto_d2` the engine fails deep in `jet_contract` ("operand 2 ... has ndim 3"), and
  `dense_entries(T, (True, 0, 1))` as designed returns shape `(4, 1)` for a scalar entry, silently. B1's reader refuses
  it (dtype `bool`) everywhere at once. (b) The dense reference's one-hot reads `D[i].shape[1]`, the Tucker rank on a
  stacked frame (`sampling_definitions.py:281`); the note does not say whether K3 refuses a stacked frame there.
  Recommended: yes, one structural check in `_setting`, since K3 rewrites that line anyway.
- **B3 (should fix: a crash on a form the note newly accepts).** A ragged index whose members are (nested) lists,
  inside a batch, under `use_jit=True` on a ragged point: `newton_cg` fails with `TracerArrayConversionError` at
  `_read_setting`'s `np.shape(sample[0])` (`proto_d2`; `mc_sgd` passes because its draw converts members outside the
  trace). The batch is a pytree, so a list member becomes a list of scalar tracers. The same under
  `jax.jit(lambda a, i: a.entries(i))(xj, [[0, 1], [1, 2], [2, 3]])`: `check_index` refuses it with a `ValueError`
  saying "numpy cannot read it as one array", which is false. The note's claim (§3.4) "works on a tuple of traced
  arrays" holds for array members only. Fix (cheap): the engine converts each member with `xnp.asarray` *before* any
  shape read (`jnp.asarray` takes a list of tracers), and `packing._index_member` reads a non-array member with the
  array module of its leaves (`tree_contains_jax`), so lists of tracers pass; or the texts say "under jit, the members
  are arrays". I would fix it: the note promises lists as members without qualification.
- **B4 (should fix: the measurement is incomplete).** The prototype does not implement D7 (the ambient transposes and
  `dense_probe` / `dense_apply` refusing one array), D8 (the engine's `_data_space_arrays` and `_check_against_z`
  refusing a sequence for apply / entries data with a `TypeError`), nor B1 to B3. Attack F on the prototype: the
  engine still says `ValueError` for an apply `y` given as a tuple; `t3_apply_ambient_transpose(packed_ww, c)` returns
  factors of the padded width silently; `dense_probe` / `dense_apply` raise a `ValueError` about the width. The 215 red
  nodes are therefore the index change's, not K3's: tests that `assertRaises(ValueError)` on an apply or entries tuple
  (for instance `test_engine_data_space.TestTheCheck.test_other_forms_raise`'s "a tuple" rows, in one loop with
  `ValueError` rows that stay) turn red only on the build. Recommended: add D7, D8 and B1's reader to
  `k3/proto_edit.py` and rerun the targeted files before the build, so the conversion script is written against the
  real list; part A's run then confirms it.
- **B5 (minor).** The frontend's ambient transposes check `packing.check_vectors(ww, order, _sample_shape(ww))`, and
  `_sample_shape` returns `()` for anything but a sequence, so a packed `ww` gets `check_vectors`' `ValueError`
  "shape has no mode" (its `_read_shape` runs before the container check) instead of the `TypeError` of the layer's
  rule. Fix: `_sample_shape` returns `(np.shape(ww)[-1],) * np.shape(ww)[0]` for an array, so the container check is
  what fails.
- **B6 (minor: the note contradicts itself).** §3.1's last paragraph says "no backend function calls them (packing's
  module docstring and `test_no_backend_module_calls_a_checker` hold)"; §0 point 1 and D12 say the batch's `check`
  does, and the texts change. D12 is right (the test's `fitting.py` branch already allows the batch's two calls; only
  its expected set changes, to the new names). Fix §3.1.
- **B7 (minor: texts the note's §1 and prose §5 do not list).** `uniform_tucker_tensor_train._check_sample`'s docstring
  names `jets.check_sample`; `w_one_hot_step`'s signature comment (`index: NDArray # (d,)+W`, now both forms);
  `_require_layout`'s docstring and its message template; the engine's member-check messages (B1); `_w_axes`' and
  `_W`'s docstrings; `prepare_batch`'s "(its sample a supercore)"; `entries.py`'s module docstring; the engine's
  module docstring at `:294` ("for entries off ``index``") and `:314-321`. And the prose's status line points to a §7
  (the frontend methods' `Raises`) that the file does not have.

The design's choices I checked and agree with: D1 (a private helper, literal twin names; one wrapper per face is not
statically readable), D2 with B1's check (the ragged layer has no `(d,)+W` array; the battery stays bitwise: the gather
reads the same integers), D3, D5 (without it a packed entries batch for a uniform point is refused by `check`,
measured), D6 (until K4), D7, D8, D9 (the exact types; D9's `numbers.Number` matches K2's checkers), D12; O1 to O6 as
recommended. O5: the 2026.5.0 call `x.entries(np.array([9, 4, 7]))` is refused, and the message and the doctest show
`tuple(index)`; I agree it should be refused (reading a 1-d array of length `d` as one point is a guess by shape).

## 2. The texts not yet in full

Part A cannot be built from revision 0's prose: prose §5 (the engine's module paragraphs and `sample` text and
example, `jets`' "Checkers" bullet, `entries.py`'s six doctests and `dense_entries`, `T3Tangent.entries` /
`entries_transpose`, `pack_batch` / `pack_sample`, `_check_against_z`, `packing`'s nine sentences, `_is_packed`),
the missing §7 (the `Raises` of the 21 frontend methods), and B7's list. All are part A's (part B changes only tests,
two page lines, one page and one example, whose texts are in prose §6 in full). **Proposal:** I write them at the start
of the build, in `k3/prose_edits.md` §5 and §7 with before and after quoted from the tree and every doctest output
pasted from a run on the prototype (extended by B1 to B4), and they get one prose review before any library line
changes, as K1's parts did (decision 28). The messages of B1, B3 and B5 go in the same round.

## 3. The conversion of the tests (part B)

I read eleven red tests of different classes and converted them in my head:

| test | how its index is made and used | conversion |
|---|---|---|
| `test_curvature.TestPlainKindsTwoHole.*` (engine) | `_plain_problem`'s sample; `_plain_blocksum` reads `sample.ndim - 1`; `:760` passes the same sample to the uniform twin | not mechanical: a tuple breaks `.ndim` (becomes `np.ndim(sample[0])`) and the uniform call (keep the array there: `tuple(sample)` at the ragged calls, or `pack_index` at the uniform one) |
| `test_sampling_definitions` (dense, 39 nodes) | `self.index = np.stack([...])`; `jnp.asarray(P.index)` (`:1319`); `self.index - np.array(self.shape)[:, None, None]` (`:1962`, negative indices by broadcasting) | `np.stack` → `tuple(...)` is mechanical (same draws in the same order); the other two need idioms: `tuple(jnp.asarray(i) for i in P.index)`, `tuple(i - n for i, n in zip(...))` |
| `test_uniform_probing.TestUT3TangentForward.test_entries` | `_index(W)` (a `broadcast_to` + zeros), shared by `v.entries` (uniform) and `leaf.entries` (ragged) | keep the fixture an array (the uniform side's form until K4/K5 and after); `tuple(index)` at the ragged call and at `dd.forward` |
| `test_uniform_probing...Derivatives`, `test_fitting` (19, through `_fits.py:107`, `_derivative_data.py:42`) | the harness hands the index to `index_to_one_hot` whatever the object's layer | `tuple(index)` at each harness call; the harness itself unchanged (the note's rule) |
| `test_sampling_uniform.TestEquivalence`, `TestTheIndex` | `case.index` for both layers; `np.resize(case.index, (rows,) + case.index.shape[1:])` builds an index of another `d` | the ragged call wrapped; the resize stays on the array, then `tuple(...)` for the ragged row |
| `test_engine_data_space.TestTheCheck.test_other_forms_raise` | one `assertRaises(ValueError)` loop over rows of which some become `TypeError` (a packed mode axis on a ragged frame; an apply / entries tuple, D8) | not mechanical: the rows split by expected type (two dicts, or `(value, exception)` pairs); a planned change of behaviour |
| `test_oracle_data_space.TestTheOraclesOwnSums...` | a mode-leading probe `y` on a ragged frame, accepted today | the expectation changes (accepted → `TypeError`): a refusal row, by hand |
| `test_packing.TestTheRuleAgreesWithTheEngine` | an array index to the engine in the table's runs | `tuple(sample)` at the engine call (the checker already took a tuple) |
| `test_jax_absent` (3) | index arrays inside the subprocess scripts (strings) | edited inside the string; the `ast` audit of asserts cannot see it: listed by hand |
| `test_dispatch` (13) | `jnp.asarray(np.stack(...))` (`:834`); `packed_index.shape` | `tuple(jnp.asarray(i) for i in ...)`; reads of `.shape` on a tuple rewritten |
| `oracle_sweeps/o1_common.py:93`, `oracle.py:37` | the test oracles read `index.shape[0]` | `np.asarray(index)` first (already at `o1_common`): an oracle may keep the array internally |

So most conversions are mechanical (`np.stack([...])` → `tuple(...)` at the made site, or `tuple(index)` at a ragged
call), but four idioms are not: an index shared by both layers (keep the array, wrap the ragged calls: the uniform side
is K4's and K5's and keeps an array there); array arithmetic or attribute reads on the index (`.ndim`, `.shape`,
broadcasting, `np.resize`, `jnp.asarray`); `assertRaises` loops whose rows change type; scripts inside strings. **What
the script does with them:** pasted (before, after) pairs as the note says, each tagged by class (MADE, CALL, IDIOM,
EXPECT, STRING); the audit accepts MADE and CALL by pattern and lists every IDIOM, EXPECT and STRING pair for the
handover, read by hand.

**How to show that no test was weakened**, beyond the note's assert audit (which a change of a fixture or a loop
escapes):

1. **Every converted node keeps its subtest count**: the tally against `k2/k2_suite_v.log.gz` lists each node of the
   red list with its count of passed subtests before and after; a node whose count drops is a finding (a fixture that
   shrank, a loop that lost rows). Only the EXPECT nodes may change, each named.
2. **The converted tests on the unchanged library.** Today's library accepts a tuple index everywhere but the batch's
   `check` and `take` (measured: `x.entries`, `t3_entries`, `tv_entries`, `dense_entries`, `index_to_one_hot`, the
   reference, the ambient transpose take a tuple; `check_sample` refuses it and `take` reads `.shape`), and jit with
   traced members. So the converted test files run on a `git archive` of K2's tree must pass, but for a recorded list
   (batch paths, jit, the EXPECT rows): that is direct evidence that the conversion changed the form and not the
   test.
3. The asserts audit as the note has it, and the hand list of IDIOM / EXPECT / STRING pairs.

## 4. The parts, the order, the stops, the evidence

**An order worth considering (for the orchestrator):** point 2 above means most of part B can go *first*, on the
unchanged library, as a pure test refactor that stays green: part B1 (the conversions that pass on K2's tree, shown
by a run), then part A (the library, the new tests, the conversions that need it: batch paths, jit, EXPECT rows),
green at its end. Gains: no red side branch, and B1's evidence is the strongest available (same tests, same counts,
green on the old library). Cost: one more review; the split of the conversions is decided by a run. If the orchestrator
prefers the note's A-then-B, I build that; the evidence of §3 holds either way.

**Steps of part A** (each leaves the tree importable; the old checkers are deleted last, when nothing calls them):

1. The texts round (§2), reviewed.
2. `packing`: `_check_against_z` (one array refused for a per-mode read; a sequence where one array is due a
   `TypeError`), `_index_member` (B3), the texts.
3. The engine: `_require_layout`; the ragged path (the container, the members converted then read, B1's check in
   `_check_stacks`); `_data_space_arrays` (D8); `w_one_hot_step`; `index_to_one_hot`. Module doctests of the three.
4. The 18 faces; the ambient transposes and the dense functions (D7, B1); the reference (B2). Their doctests.
5. The batch (`check` three-way, `_w_axes`, `_W`, `take`), `pack_batch`, `pack_sample`; `_is_packed`; the translation.
6. The frontend (`tucker_tensor_train.py`, `manifold.py`, the uniform `_check_sample`, `_sample_shape` for B5).
7. The old checkers deleted; the scan `k3/k3_sites.py` (no OLD site outside `packing` and the uniform frontend).
8. The new tests of the note's §5.1 plus B1 to B3, B5 rows; a targeted run of the touched files.
9. The `-v` suite (detached, `-n 2`), recorded per subtest as `k3/partA_EXPECTED_RED.txt` with `k3/red.py`'s causes
   (rewritten for the real messages), every page one by one, the examples, the module doctests.

**Where I stop and tell the orchestrator:** anything red at step 8 or 9 that is not one of the recorded causes; a
battery row that is not bitwise; any test that can only pass by being weakened; a released behaviour found to change
beyond the note's §3.12 table.

**The evidence, long runs first, one at a time, detached:** the suite `-v` at `-n 2` gzipped into `k3/`, tallied
against `k2/k2_suite_v.log.gz` (`k1/tally.py --part=k3`), every changed node and subtest count named; the gate
(`run_gate.sh --detach -n 2`: module doctests, quickstart, the pages one by one, the 14 examples with their printed
numbers diffed against `569baaa6`'s, Sphinx `-W`); the slow tier serially (K3 reaches the translation and the entries
fits); the battery (`k3/battery.py`, bitwise, on `569baaa6` and the build, numpy and jax); the public surface
(`k2/surface.py --diff`); the import graph (no new edge but `jets` → `packing`, `entries` → `packing` and whatever B1
adds; no ragged module importing a uniform one); the floor environment `tttt` on the new and changed test files and the
touched modules' doctests; the mutations of the note's §5.3 plus B1's and B3's; the scan; the `typ.Any`s removed and
left (`k1/any_table.py --base 569baaa6`); a "nothing else moved" battery: the engine's outputs for probe and apply
(every public name, both call types, `K`, `C`) bitwise on the two trees, since K3 edits the code they run through.

## 5. Risks I see, as someone who did not write the design

- **A check moved from the container to the caller.** One array guaranteed the members' shapes, dtype and count; a
  tuple guarantees nothing. Every place that used to read the array whole must now check what the array gave for free
  (B1, B2). I would grep the build for every read of an index member and ask of each what a member of another shape,
  dtype or kind does there.
- **Pytrees.** A ragged index in a batch is now a tuple whose members may be lists or ints, each a pytree leaf or
  several; jit, the use_jit auto-convert, `take` and `pack_batch` each meet that (B3). The tests should run every batch
  path with list and int members, jitted and not.
- **Shared fixtures.** Tests that use one index for both layers are where a careless conversion makes K4 and K5
  re-convert them, or silently hands the uniform layer a tuple it accepts only until K5.
- **The red list is the index change's, not K3's** (B4): the conversion script must be written against the build's run.
- **Released behaviour:** a backend `t3_*` called on a uniform point ran in 2026.5.0 and now raises; the one test that
  relied on it (`test_curvature.TestPlainKindsTwoHole.test_uniform_supercores`) is the only user in the suite, and
  T3Polynomial calls none of the 18 faces (grep of `t3polynomial/` and `scripts/`); the research repo was not
  scanned.
