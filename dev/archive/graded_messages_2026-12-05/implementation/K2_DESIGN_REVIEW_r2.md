NOT YET

# K2 design review, round 2

Reviewer (Claude), 2026-12-01, on `graded-messages` at `6229d101`. Read: `K2_DESIGN_RESPONSE_r1.md`; `K2_DESIGN_NOTE.md`
revision 1 (the banner, §2, §4's table, §5.4, §6, §7, §8, §9); `k2/packing_draft.py` (every changed function);
`k2/prose_edits.md` §2.2(e); `k2/sites_6229d101.md` §E; the orchestrator's rulings 85 to 87.

**The prototype rebuilt** from `git archive 6229d101` (`t3toolbox/`, `tests/`) and `k2/proto_edit.py`: the draft copied
byte for byte, the diff of the five existing modules identical to `k2/proto_code_diff.txt`. Deleted at the end.

**Summary.** Every round-1 finding is resolved as written, and so are the rulings. The recount for the maintainer is
right (§3). One new should-fix finding, introduced by finding 2's fix: the member test refuses numpy scalars, and the
library's own `z` for apply and entries at `W = ()` **is** a numpy scalar, so the data checkers refuse the library's
output, and data the engine accepts (finding R2-1). A one-line change resolves it. Everything else is minor.

---

## 1. Round 1's findings, against the revised draft and note

| | finding | now |
|---|---|---|
| 1 | §5.4 overcounted the alias | **resolved**: recount checked in §3 |
| 2 | non-array members passed the checkers | **resolved for objects**: an object whose `.shape` is not its array's is a `TypeError` in `check_vectors`, `check_probe_data`, `check_apply_data`, both full-weight checkers of probe and entries, and `pack_vectors` (measured). **Overshoots on numbers**: R2-1 |
| 3 | `check_probe_data` overclaimed for `z`, `r`, `c` | **resolved**: the docstring says it is `y`'s checker, that `z`, `r`, `c` are exact on `C` and have no public checker, and that the engine checks them; a test row pins the limit |
| 4 | D2 not uniform | **resolved**, with one exception kept on purpose (the jet shape's one reader names its caller). I agree: one wording for one argument across the library is worth more than the prefix |
| 5 | one object, two names | **ruled**: `vectors`, `sample`, `shape`/`mode_sizes` explained once |
| 6 | the re-export and the released names | **resolved**: the grep in §7, the rule for new code in §4's table, the P19 list |
| 7 | the schedule | **resolved**: the core's mode-leading acceptance ends in K3; the block weight's two statements are on K5's list |
| 8 | `affine_jet`'s mixed forms | **ruled and done**: a `TypeError` both ways (measured) |
| 9 | D1 for the layer | **ruled** |
| 10 | nits | taken: `_read_stack`, `_index_member`, the private link |

## 2. My tools on the revised prototype, current environment and floor (`tttt`)

| tool | current | floor |
|---|---|---|
| `k2_packers_dense.py` | 4,916 checks, **1 differs**: `pack_vectors([np.float64(1.0)] * 3)` is now a `TypeError` where my table expected a `ValueError` | the same |
| `k2_under_jit.py` (every public function traced; tracers pass the member test, being `jnp.ndarray`s) | **PASS** | **PASS** |
| `k2_rule_table.py --full-checker 'check_{kind}_full_weight'` | **376 verdicts, PASS** | **PASS** |
| `k2_old_vs_new.py` | 131 + 8 + 3 + 3 rows; **2 differ**: the old row "a 0-d member (a Python float)", `[1.0, ww[1], ww[2]]`, for probe and apply, now a `TypeError` where the old `check_sample` gave a `ValueError` | the same |
| `r10_rule_table.py` (five places, the moved core) | **1,308, PASS** | |
| `packing_draft.py` doctests | pass | pass |

The three differences are one rule: a Python or numpy scalar member is now a type error. For input jets that is
harmless, since a scalar fails by its axis count either way and only the exception type moves. But the note's §6.1
still says the old table's refusal rows keep a `ValueError` "but for two rows" (the packed array, the nested member).
The Python-float row is a third; finding R2-1 decides which way it goes. My tools are left as they were: they record
the round-1 expectation, and the difference is this finding.

**On `pack_vectors` refusing non-array members** (the orchestrator's question). Yes, right for a packer: it read
`v.shape` before, so an array was always meant, and a type check refuses early with a clear message. It holds under
`jit`, where a member is a tracer and so a `jnp.ndarray` (`k2_under_jit.py`, `pack_vectors under jit`). A numpy
matrix, being an `ndarray`, passes. Numbers: R2-1 again.

**The targeted run** (`test_jets`, `test_import_graph`, `test_data_metric`, `test_least_squares_oracle`,
`test_oracle_data_space`, `test_sampling_uniform`, `TestInputJets`, `test_frontend_sampling`,
`backend/test_uniform_fitting`; `-n 2`): **3 failed, 141 passed, 4,220 subtests**, the three failures exactly the
three planned edits (the `jets` import pin; `test_the_slots_of_affine_jet`, `:2175`;
`test_affine_jet_promotes_and_checks_only_the_shapes`, `:2201`). The module doctests of `jets`, `common`, `fitting`,
`ut3_operations` and `sampling_variables` pass (28), as do `packing`'s. (`test_dispatch` was in a first run but exceeds
a ten-minute limit at `-n 2`; it was not rerun. The note's new `test_packing_runs_under_jit` is the build's.)

## 3. The recount for the maintainer (§5.4): right

The 67 `typ.Any`s of K1's table (`k1/any_table.py`), classed in `k2/sites_6229d101.md` §E:

- **17 take the alias:** the batch's 6, the engine's 9 (with `computed_names` and its three checkers'
  `value`), and two privates (`_check_data_space`'s and the moved core's `value`).
- **24 take `RaggedOrPacked`:** K2's 3, the steps' 15, and six private ones in pairs: the batch's `data_metric` `r` and
  its return; `_take_data_space`'s `value` and return; `_probe_pairs`' `r` and `full_weight`.
- **4** are deleted in K3, and **22** are not forms. The total is 67.

I checked the implementer's point beyond mine. `_probe_pairs` (`jets.py:398`) refuses a tuple `r` with a packed full
weight, and the reverse, in both directions. So its two arguments do co-vary, and the `TypeVar`, used twice, says
exactly that. The case for the maintainer is now fair. It covers what the alias is for and what it is not; why a
`TypeVar` cannot do it (fields; a single use); what survives K3 and K5; the entries index's members, which the type
does not describe; that the alias is annotation only and can wait; and the name candidates.

Two stale phrases remain in §5.4 (finding R2-3).

## 4. What the revision introduced

- **`check_vectors`' messages say `vectors[i]`.** These are clear alone. From K3 the ragged frontend relays them for
  `x.probe(ww)`, whose argument is `ww`: K3's design should say whether the frontend lets "vectors" stand. One word;
  not K2's.
- **A numpy array as `shape` refused (D14, a `TypeError`).** Consistent with D1, and argued (the sizes are static; no
  library caller passes an array). The message, "shape is a tuple or a list of integers, the mode sizes ...; got a
  ndarray", reads clearly alone.
- **`stack_shape=2`:** "stack_shape is a tuple of integers, the stack of base points C; got a int". Consistent; the
  article is a nit.
- **The size reader names the caller's parameter:** `shape` in the checkers, `unpack_vectors: mode_sizes` in the
  unpacker. Consistent with D2 (checkers unprefixed, packers prefixed).
- **The one exception kept** (the jet shape's reader names its caller, "check_vectors: order is the jet shape, ..."):
  accepted, as above.
- **`affine_jet`'s mixed forms:** a `TypeError` both ways (measured). The three planned test edits are the import pin,
  `:2175` and `:2201`.

## 5. Findings

### R2-1. Should fix. The member test refuses numpy scalars, which are the library's own `z` at `W = ()`

**Place.** `packing_draft.py`: `_check_data`'s `is_ndarray(value)` for apply and entries (`:558`) and per probe mode
(`:553`); `_require_input_jets` (`:415`); `pack_vectors` (`:219`).

**Evidence** (on the prototype):

- `x.entries(np.array([1, 2, 3]))` and `x.apply(ww)` with one sample (`W = ()`, `C = ()`) return a `numpy.float64`,
  not an `ndarray`.
- `check_entries_data(that, (1, 2, 3))` raises "the data y of the entries kind is one array (numpy or jax), of the
  type of z; got a float64". `check_apply_data` does the same for the apply `z`.
- The old `check_data` accepts a numpy scalar `y`, and so does the oracle (`f` of an entries batch with
  `y = np.float64(1.0)` computes).
- A full weight given as a number at `W = ()` is refused the same way.

From K3 the batch's `check` is composed of these checkers, so it would refuse a batch the engine accepts. That is a
checker stricter than the library's own outputs, and a regression of `check` at `W = ()`. Finding 2 asked to refuse
objects whose `.shape` is not their array's; a number's shape is honest.

**What would resolve it.** Accept numbers wherever the member test stands: `is_ndarray(v) or isinstance(v,
(numbers.Number, np.generic))`. A number is a 0-d array in numpy's model, so it then passes or fails structurally like
any 0-d array: for input jets and probe modes it fails by axis count with a `ValueError`, which restores the old
table's Python-float row. Every other object stays a `TypeError`. Add the rows: the library's own `z` at `W = ()` for
apply and entries passes `check_*_data`; a number full weight at `W = ()` passes; a Python float input-jet member is a
`ValueError` again. Update §6.1's "but for two rows". If the orchestrator prefers the other reading (a scalar member
of input jets a `TypeError`), keep that one case but still accept numbers as apply and entries data and full weights:
that is the bug.

### R2-2. Minor. `affine_jet` crashes on a list member of a direction

`affine_jet(ww, [w.tolist() for w in ww])` gives `AttributeError: 'list' object has no attribute 'shape'`. It predates
K2, but K2 annotates `affine_jet` and puts it under D1's rule, by which a member that is a list is a container error,
a `TypeError`. One line, or a note for K3/K7.

### R2-3. Minor. Two stale phrases in §5.4

- The table's last row says "35 copies of a long `Union`"; after the recount it is 17.
- "If he rules in K2: ... the engine and the steps in K5": the steps now take `RaggedOrPacked`, not the alias.

These are the maintainer's text; correct them before it goes to him.

### R2-4. Nit. §4's table could carry one more row

The engine reads `C` its own way (`sampling_variables.py:1075`, `np.shape(D[0])[:-2]`, a slice on uniform), beside
the new `frame_stack_shape`: a second statement, which K5's shape reads end.

## 6. Verdict

NOT YET on R2-1 alone. When it is changed in the draft and the note, I rerun my four tools and the member rows (a few
minutes). R2-2 to R2-4 can be answered in the response, without a further round.
