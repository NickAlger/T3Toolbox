# K2 reviewer's prenotes: my own first look, before the design note

Reviewer (Claude), 2026-12-01, on `graded-messages` at `6229d101` (tree clean but for the maintainer's untracked
files). Written before the implementer's `K2_DESIGN_NOTE.md` exists, so that the review is not anchored on it. Every
`file:line` is at `6229d101`. Nothing in the repository was changed but this file and `k2/reviewer_tools/`.

**Read.** `K_BRIEF.md`, `BRIEF.md`; `CLAUDE.md`; `docs/naming_conventions.md`, `docs/contributor/signature_style.md`,
`docs/batching_and_stacking.md` ("Start here"), `docs/uniform_equivalence_contract.md`,
`docs/contributor/testing_strategy.md`; `PACKING_PLAN.md` whole; `PACKING_PLAN_NOTES.md` §3; the critic's
`REVIEW_r1.md` §1 and its scripts `e5_take_wrapped.py`, `e8_rev4_checks.py`; `LOG.md` "K1 complete";
`K1_part5_PLAN.md` §4, §5; `K_ARC_DECISIONS.md` 29, 43, 53, 64, 78, "The session resumed", the maintainer's
instructions (the name, the open union alias); `K_REVIEWER_CARRYOVER.md`; `K1_DESIGN_REVIEW_r1.md` for the form.

**Traced.** `TuckerTensorTrain.probe` (`tucker_tensor_train.py:3660`) -> `jets.check_sample` -> `probing.t3_probe` ->
`sampling_variables` (`_read_setting` :1060, `_check_stacks` :1099, `_data_space_arrays`, `_check_y`,
`_check_full_weight`, `_check_block_weight` :1177-1280, the uniform packing at :1949-1975); `TuckerTensorTrain.entries`
(`:3458`, `_as_index` :63) and `entries_ambient_transpose` (`_sample_shape` :71); `probe_corewise_transpose` with a held
`c` (the engine's `_check_held` / `_check_form` :1343); `UniformTuckerTensorTrain._check_sample`
(`uniform_tucker_tensor_train.py:52`) -> `ut3_sampling.ut3_probe` (`:68`, the mirror) and `ut3_full_sum` (a packed
apply sample built in place); `backend/common.py` (`NDArray` :75, `xcat` / `xappend` / `xprepend` :362-431);
`ut3_operations.pack_vectors` / `unpack_vectors` / `is_packed` / `pack_if_ragged` (:128-207); `jets.check_sample`,
`_require_input_jets`, `_check_of_type_of_z`, `_check_against_z`, `check_data`, `_read_block_weight`,
`_kind_and_order`, `affine_jet`, `probe_data_metric`'s signature; `contractions._read_order` (:539);
`backend/fitting.py` (the batch :70-320, `_stack_of_frame` :346, `_y_metric_y_terms` :358, `_check_data_space`,
`_selected`); `uniform_fitting.pack_sample` / `pack_batch`; `tests/test_jets.py` `TestCheckers` (:569-913);
`tests/test_import_graph.py`; `docs/conf.py` (autoapi, the verbatim-signature filter, the duplicate-binding skip).

---

## 1. What each function of §3.1 must guarantee and refuse (before seeing the design)

Measured on today's functions with `reviewer_tools/today_packers.py` (prints each case) and
`reviewer_tools/k2_packers_dense.py --api old` (my loops validated against today's packer: 4,860 checks numpy, 4,560
jax, 0 failed; the refusal rows printed with what the design owes).

### `form_of(value)`

- **Guarantee:** reads the container type and nothing else: `tuple`/`list` -> `'ragged'`, a numpy or jax array of any
  rank (a tracer included: it is a `jnp.ndarray`) -> `'packed'`, anything else a `TypeError`. It must **never** call
  `np.shape` / `np.ndim` / `np.asarray` on the container: `np.shape((tracer, tracer))` raises
  `TracerArrayConversionError` under jit and copies device arrays to the host eagerly (measured); `np.shape(obj)`
  returns an object's own `.shape` attribute (a dataclass with `.shape = (4, 5, 6)` reads as `(4, 5, 6)`, ndim 0: the
  critic's E5, reproduced); `np.shape` of a list of equal-width arrays is `(d,)+...` (a list read as one array).
- **Refuse:** a generator, a set, a dict, `range`, a str, `None`, a Python or numpy scalar, an object with `.array`
  (the future `PackedVectors`). Its return could be annotated `typ.Literal['ragged', 'packed']` (works on 3.9).
- **One wording.** The notes §3b give the reader its purpose: "so every refusal has one wording and a test can pin
  it". A function that returns a string does not give one wording: each caller in K3 and K5 (93 container reads,
  `K_MEASUREMENTS.md` M4) writes its own message, the multiplication decision 64 is fighting for the shape rule. I
  expect a **raising helper** beside it (private or public: e.g. `_require_form(value, form, what, fix)`), used by
  packing's own functions now and by the engine and `jets` later. For the design to decide; I will ask for it.
- Naming: `form_of` returns `'packed'` while `frame_form` (`sampling_variables.py:1717`) returns `'uniform'` for the
  same layer. Two readers, two words. Not wrong (an object is packed, a frame is uniform), but the docstring should
  say so.

### `pack_vectors(vectors, N=None, len_P=0)`

What today's does (`ut3_operations.py:128`), case by case:

| input | today | owed |
|---|---|---|
| `N` below the largest width, `N = 0`, `N = -1` | numpy's `ValueError: index can't contain negative values` | `ValueError` naming `N` and the width |
| `N = 6.0` | numpy's `TypeError: pad_width must be of integral type` | `TypeError` (`operator.index`); a numpy integer accepted |
| members whose lead differs (`W` 3 against 2, or 3 against **1**), or whose rank differs | `ValueError` (its own; exact tuple equality, no broadcasting: good) | the same |
| jet sizes differing by mode, `len_P=1` | packs, zero-filled to the largest: good | the same, stated as coefficients |
| the same with `len_P` forgotten | refused by the lead check: good | the same |
| `len_P` beyond a member's axes, or negative | numpy errors from inside `np.pad` / `np.stack` | `ValueError` naming `len_P` |
| a single (packed) array | `ValueError: The truth value of an array ... is ambiguous` (`if not unpacked_vectors`, :156) | a form refusal naming that it is already packed |
| a generator; a dict | `TypeError` 'not subscriptable'; `AttributeError` | a form refusal |
| members that are Python lists; 0-d members | `AttributeError`; `IndexError` | `TypeError`; `ValueError` |
| `d = 1` | `(1,)+lead+(N,)`: good | the same |
| `d = 0` (an empty list) | returns `np.array(())`, shape `(0,)`, numpy float64 whatever was asked | `ValueError` (no `(d,)+lead+(N,)` exists; `PackedVectors` needs `ndim >= 2`) |
| an empty sample stack `W = (0,)` | `(d, 0, N)`: good | the same |
| a member of width 0 | packs: good (the plan's `0 <= Ni <= N`) | the same |
| a jax member beside numpy ones | a jax array, float32 with x64 off (the library's inferred dispatch): acceptable | stated |
| float32 beside float64 | float64 (`stack` promotes) | stated |

- **Guarantee:** `(d,)+F_in+lead+(N,)`; every padded slot exactly `+0` of the result's dtype (my loops check the sign
  bit); values bitwise the members'; a new array (no aliasing).
- A packer cannot know whether it packs a sample (jet sizes may differ: `len_P`) or an object of the type of `z`
  (jet axes must agree: `len_P = 0`). `PackedVectors.pack(vectors, N, order)` in K4 turns `order` into `len_P`, so a
  probe `y` packed with its `order` would have mismatched jet axes zero-filled silently. A note for K4, not a K2 defect.

### `unpack_vectors(packed, mode_sizes)`

Today's (`:179`) has **three silent wrong answers**, all structural:

- fewer widths than `d` (`(4, 5)` for `d = 3`): returns two members, a mode dropped, no error;
- a width above `N` (`(4, 5, 9)`, `N = 7`): returns a member of width 7, no error;
- a negative width (`(4, -1, 6)`): `[..., :-1]` returns width 6, no error.

More widths than `d`, and a 1-d array, crash with an `IndexError`; a tuple gives `TypeError: tuple indices must be
integers`. **Owed:** `len(mode_sizes) == packed.shape[0]`, `0 <= Ni <= N`, `ndim >= 2`, integral sizes, a form refusal
for a sequence. A width of 0 is legal. The members are **views** of the packed array (numpy, measured): the docstring
should say "the arrays may be views of `packed`" (K1's wording for aliasing, decision 67).

### `pack_index(index)` / `unpack_index(index)`

- `pack_index`: a tuple or list of `d` members of **one** `W`, exact (`W` of 1 against 7 refused: no broadcasting,
  ruled notes §4), integer dtype (a float **and a bool** member refused: a bool array indexes as a mask in numpy, other
  semantics), `d >= 1`. Members may be Python ints and lists: K3's `x.entries((1, 2, 3))` and `[9, 4, 7]` ride on it
  (plan §4.2). So the dtype is read as `member.dtype` when there is one and `np.asarray(member).dtype` only for Python
  objects: `np.asarray(tracer)` raises under jit (measured). An empty list member is `float64` and is refused, as
  numpy's own `dense[([], [], [])]` refuses it.
- `unpack_index`: `(d,)+W` integer array -> tuple of `d` arrays (views); a sequence refused; a 0-d array refused.
- **One wording:** the plan's refusals name `tuple(index)` (§3.2, §3.3) while §3.1 adds `unpack_index`. Pick one.

### The checkers

- **Read member by member, never the container** (as `form_of`). Today `_check_of_type_of_z` reads the entries
  index's `W` as `np.shape(sample)[1:]` (`jets.py:1822`) and the engine as `np.shape(sample)[1:]` (`sampling_variables.py:1077`): on K3's
  tuple index that is right eagerly by coincidence and raises under jit. The new checkers read `index[0]`.
- **Refuse the packed form of every per-mode argument, the sample included.** A data checker handed a packed sample
  reads `N_i` off `sample[i]` as the padded `N` for every mode, and would accept a `y` padded to `N` and refuse the
  real one. So `check_probe_data(value, sample, ...)` checks the form of `sample` too, not only of `value`.
- `check_vectors(vectors, order, shape)`: `_require_input_jets` (`jets.py:1669`) is the model: `d`, each `N_i`, at
  least `len(order)+1` axes, each jet axis `>= 1` slot, one `W`; `order` through `contractions._read_order` (a list,
  `0`, `(1.0,)`, `(True,)` a `TypeError`; `(-1,)` a `ValueError`: `test_jets.py:669-676`).
- `check_index(index, shape)`: `d` members, one `W`, integer (not bool). Values are not looked at (as today).
- `check_{probe,apply,entries}_data`: see Q1 below. Their annotations can be precise (ragged only): probe
  `value: typ.Sequence[NDArray]`; apply and entries `value: NDArray`. `form_of`'s `value: typ.Any` is the one
  `typ.Any` with a reason (it reads any object).
- `shape` in `check_vectors(vectors, order, shape)` and `mode_sizes` in `unpack_vectors(packed, mode_sizes)` are the
  same tuple under two names in one module. Minor; for the design.

### `frame_stack_shape(frame)`

Today's `fitting._stack_of_frame` (`backend/fitting.py:346`) reads `np.shape(frame[0])[1:-2]` on uniform and
`np.shape(frame[0][0])[:-2]` on ragged: keep the two branches (the uniform one reads the supercore's own shape, not a
slice: §1.6's rule). The engine reads `C` its own way, `np.shape(D[0])[:-2]` (`sampling_variables.py:1075`), a slice
on uniform: a second statement, K5's to end (§6's shape reads). Callers today: `fitting.py:630` and two tests.

---

## 2. The rule in a sixth place

- `k1/reviewer_tools/r10_rule_table.py` **passes on `6229d101`**: 1,308 verdicts, all agree (1.5 s).
- `k2/reviewer_tools/k2_rule_table.py` reuses its cases and expected verdicts and adds the column `packing`
  (`check_{kind}_data` on `y`, the sample in K3's ragged form, the index as `tuple(index)`), plus, with
  `--full-checker 'check_{kind}_full_weight'` (or whatever the design names), the full-weight rows; plus **form rows**
  (a probe `y` packed or mode-leading with every `N_i` equal; an apply / entries `y` given as a tuple; an index given
  as one array, to `check_entries_data` and `check_index`; a packed sample to `check_vectors`), expected to raise
  `--form-error` (default `TypeError`). Validated on a scratch stand-in of the plan's module (376 verdicts PASS; a
  mutant letting `y`'s `W` be 1 gives 12 disagreements). On today's tree it runs the old column: 172 verdicts PASS.
- `k2/reviewer_tools/k2_old_vs_new.py`: the old checkers against the new on `TestCheckers`' own tables
  (`test_jets.py:605-771`), 145 rows, exception type included, each classed `same` (131), `form` (8: a wrong container,
  where the old checkers raise `ValueError`), `reversed` (3: by design, K3's forms: a nested-list index is accepted, a
  one-array index and a mode-leading `y` with equal `N_i` are refused), `n/a` (3: the `kind` argument and the entries
  kind's jet shape have no counterpart). On today's tree every old verdict reproduces the test's.

## 3. The four questions K1 handed to K2: my view, before the implementer's

**Q1. A public checker for the full weight.** The plan's `check_probe_data` is documented "y, a full weight, a
residual" (§3.1). That is three rules, not one:

| object | `W` axes | `C` axes | `K` | where the rule is stated today |
|---|---|---|---|---|
| `y` | exact | 1 or full | never | `jets.check_data`, the engine's `_check_y` |
| the full weight | 1 or full | 1 or full | never | the batch's `check`, the engine's `_check_full_weight` |
| a residual `r`, a held `c` or `Jp` | exact | exact | `c`, `Jp` carry it | the engine's `_check_form` (exact) |

So with `y`'s rule, `check_probe_data` refuses legal full weights (a `W` of 1) and is **looser than the engine** for a
held `c`: measured, `jets.check_data('probe', (), ww, c, (2,))` passes a `c` with a `C` of 1 that
`probe_corewise_transpose` refuses (`the held Jp[0] has shape (7, 1, 4); expected (7, 2, 4)`). My view:

- the three data checkers are **`y`'s checkers**, and their docstrings say so (not "a full weight, a residual");
- **public full-weight checkers, three, one per kind** (`check_probe_full_weight`, ...; the name is the design's):
  the rule (each `W` and `C` axis 1 or full, the modes' one pattern of size-1 axes) is the fiddly kind the razor sends
  to the backend; the batch's `check` is then "composed of them" as the plan says, with no private cross-module call
  (today `jets._check_of_type_of_z`, `fitting.py:230`); three names at almost no cost. The alternative (no public
  checker) is defensible: a backend user already checks a full weight with
  `LeastSquaresBatch(kind, order, sample, full_weight=w).check(shape, C)` (the tests do exactly that,
  `test_jets.py:599-602`). I would accept either with the reason written down; not a keyword argument on the data
  checkers (a switch, G3);
- **no checker for objects with `K`** (`c`, `Jp`): exact everywhere, checked by the engine on entry; and no public
  checker for the block weight (plan §12.3, accepted; a one-line shape equality).

**Q2. Where the rule core lives.** `packing.py` is the one module every user may import (it imports only `common` and
`contractions._read_order`; `jets`, the engine, `fitting` and the frontends sit above it), so the core goes there,
private, with the public checkers on it. Today the rule is stated in `jets._check_against_z` (`jets.py:1833`; used by
`check_data`, the batch's `check`, the oracle's sums) and again in the engine (`_check_y`, `_check_full_weight`,
`_data_space_arrays`); the block weight in `jets._read_block_weight` and the engine's `_check_block_weight`. The core
must take what the oracle and the engine need beyond the public checkers: a packed object read whole against
`(d,)+F+W+C+(N,)` (the public checkers refuse that form), and a caller's name for the messages (the engine's tests
match `'sampling_variables: ...'`). **K2 should not rewire** `jets`, `fitting` or the engine (it is additive; their
messages are matched by tests; `test_import_graph.py` pins `jets`' imports to exactly `{common, contractions}`), so
K2's checkers are, for a while, a third statement: the rule table is the guard. **The design note should schedule
each removal by name:** `jets._check_against_z` / `_check_of_type_of_z` in K3 (with `check_data`; the batch's `check`
and the oracle's sums repointed), the engine's three in K5, and `_read_block_weight` / `_check_block_weight` (a shared
private block-weight check in `packing` would serve the engine, the metrics and the batch).

**Q3. `RaggedOrPacked` as a constrained `TypeVar`.** It says: at each call every parameter annotated with it is in
one form, and the result is in that form (no mixing; form preserved). It does not say:

- that a **list** is accepted: the constraint is `Tuple[NDArray, ...]`, so a list argument is statically illegal while
  the library accepts it; and two of the five functions to be annotated return a **list for a list**: `affine_jet`
  with no direction returns `ww` as given (`jets.py:1562`), `xcat` with an empty side returns the other side as given
  (`common.py:380`, `:382`); the others return a tuple. So the plan's "(whose empty-sequence branches return tuples)"
  (§3.3) is false for `xcat`. Either those two return `tuple(...)` (canonical out) or the type's docstring says "a
  list is accepted as a tuple; the ragged result is a tuple" and the two are fixed. `Sequence[NDArray]` as the
  constraint would be honest on input and weak on output; I prefer `Tuple` plus the fix;
- **mixing raises** at run time with **three exception types today**: `probe_data_metric` and `xcat` a `TypeError`,
  `affine_jet` a `ValueError` (measured). One rule (ruling 53) is K2's to set, since K2 annotates exactly these;
- nothing for a function that **takes one form and returns the other** (the packers): those take concrete types;
- `Optional[RaggedOrPacked]` (the full weight of `probe_data_metric`) is fine: `None` binds nothing.
- **The rendered docs** (a toy build of mine with the repo's autoapi templates, Sphinx 9.0.4, sphinx-autoapi 3.8.0,
  `-W`, scratch only): the signature block shows the source verbatim, so the reader sees `r: RaggedOrPacked, # ...`;
  the Parameters field shows `r (RaggedOrPacked)` linked to `common`'s page, which shows **only the name and its
  docstring, not the definition** (as `NDArray` today: a bare name). So the `TypeVar` needs an attribute docstring that
  states the contract in words. **A trap:** napoleon reads an attribute docstring whose first line is "phrase: text"
  as `Type: phrase` (my first try rendered "Type: A per-mode object in one of its two forms, the same form in and
  out"). No `-W` warning from the `TypeVar` itself. The constrained `TypeVar` over a `Union` (`NDArray` with jax) is
  accepted at run time on Python 3.9 (checked in the floor environment).
- The plan's "the extension is not in the local environment" (§7 K2) is stale: Sphinx and sphinx-autoapi are in the
  `t3toolbox` environment, and K1's gates ran `-W` locally.

**Q4. A plain union alias for objects held in either form.** What the maintainer needs to see, I think:

1. The difference in two lines: the `TypeVar` binds ("the same form throughout this call, and the result in it"); the
   union does not ("either form; nothing said about the other arguments"). A dataclass field or an argument that does
   not co-vary with a result cannot take the `TypeVar` (a lone `TypeVar` is meaningless to a checker, and a dataclass
   field would make the class generic).
2. Where it would go: the "two forms, held" class of K1's `typ.Any` table (`K1_part5_PLAN.md` §5): the batch's fields
   and `__init__` (`sample`, `y`, `full_weight`), the engine's and `computed_names`' `sample` / `y` / `full_weight`,
   the steps' `full_weight`, the private checkers' `value`. After K5 the engine's form is fixed by **the frame's**
   layer, a dependency on another argument no annotation expresses; the union is the honest type there.
3. **The precedent already in the tree:** `Vectors = typ.Union[typ.Sequence[NDArray], NDArray]`, defined twice and
   not exported (`ut3_sampling.py:41`, `utv_sampling.py:26`), which K5 removes from the twins (§3.3). Without a home in
   `common`, the alias disappears while the held objects remain.
4. The options: a named alias in `common` (its name his; his criterion for `RaggedOrPacked` applies); the union
   written out at each site (no new name; about 45 characters, which moves the shape-comment columns); or `typ.Any`
   until the audit after K7. And how each renders (as above: a bare linked name plus its docstring).
5. A caution: K3 accepts Python ints and lists as members of the ragged entries index, so `Sequence[NDArray]` is
   narrower than what is accepted there.

K2 does not need it to be built; it is annotation only and can land in K2 if he answers, or in the audit.

## 4. What looks wrong or incomplete in the plan's K2 for today's tree

1. **The move of `pack_vectors` / `unpack_vectors` has no slice.** §3.1 says "Moved here" (from `ut3_operations.py:128`,
   `:179`); §7 K2 says "nothing calls it yet but its tests"; the deletion lists name `is_packed`, `pack_if_ragged`,
   `pack_sample` (K5) but never the old two. Today they have library callers in `jets` (texts), `uniform_fitting`,
   `ut3_operations` itself (`pack_if_ragged`), `ut3_sampling`, `utv_sampling`, the translation
   (`t3toolbox/optimizers.py:222`, `:243`), nine test files and two pages (`docs/glossary.md:113`,
   `docs/uniform_equivalence_contract.md:113`). If the new ones are stricter (they must be: §1 above), two packers
   with different contracts coexist. The design note must say: moved now (callers repointed, the old names deleted or
   re-exported, and how autoapi then documents a re-export), or new beside old until a named slice.
2. **The eight texts naming `ut3_operations.unpack_vectors(packed, mode_sizes)`** (decision 78: six in `jets.py`, two
   refusal messages at `:417`, `:520`; the translation's two calls) are K2's per K1's list. Tests match only the
   substring `unpack_vectors` (`test_jets.py:230-234`), so naming `packing.unpack_vectors` breaks none.
3. `check_probe_data`'s "y, a full weight, a residual" (Q1): measured looser than the engine for a held `c`.
4. §3.3's claim about the empty-sequence branches of `xcat` (Q3).
5. §7 K2's test list asks `form_of` to refuse "a `PackedVectors`", which does not exist until K4: a stand-in object
   with `.array` and `.mode_sizes` (my tools use one).
6. §7 K2's "the extension is not in the local environment" (Q3).
7. The tier test `test_jets.py:865` (`test_no_backend_module_calls_a_checker`) lists the old checker names only; the
   new ones (defined in `packing`) are invisible to it. And `tests/test_import_graph.py` should pin `packing`'s
   imports to exactly `{common, contractions}` and the names it takes from `contractions` (my `k2_import_graph.py`
   does both; today's baseline: the backend graph acyclic; 30 edges from non-uniform modules to uniform ones, among
   them `sampling_variables`, `fitting`, `data_preparation` -> `ut3_operations`, which K5 should end through
   `packing`).
8. `docs/api_reference.rst:95-140` lists the backend modules by hand: `packing` belongs under Sampling or
   Infrastructure (not a `-W` matter: the toctree is autoapi's whole tree). `naming_conventions.md`'s module map:
   `packing` has no family prefix, like `jets` and `contractions`.

## 5. The risks I rank highest

1. **The data checkers' contract** (Q1): one function for three rules; the wrong one is a checker looser than the
   engine, the thing ruling 64 exists to prevent. Every later slice builds on it.
2. **The packers' edge cases:** today's `unpack_vectors` drops a mode, truncates a width and wraps a negative width
   silently; `pack_vectors` answers a too-small `N` with numpy's `index can't contain negative values`, returns a
   `(0,)` array for `d = 0`, and crashes on list or 0-d members. K4's `PackedVectors` and K5's engine will call these.
3. **The move** (§4.1): unscheduled; two contracts side by side.
4. **The exception type of a wrong container**, born here (ruling 53): `TypeError` for a container, `ValueError` for a
   size is my view (it matches K1's metrics and `_read_block_weight`); 8 rows of the old tables change type, which the
   note must state. K3's rewrite of `TestCheckers` inherits it.
5. **Shapes read through a container** (`np.shape(tuple)` under jit; `.shape` attributes; `np.asarray(tracer)` for a
   dtype): every checker and `pack_index` must be traceable. `k2_under_jit.py` traces each public function.
6. **One wording for the form refusals** (§1, `form_of`): without a raising helper the wording multiplies in K3/K5.
7. **The interim third statement of the rule** (Q2) and the removal schedule, block weight included.

## 6. The checks I intend to run (design, then build)

On the design note: every signature against §3.1 and the cases of §1 here, one by one; the decision on each of Q1 to
Q4 with its reason; the removal schedule (Q2); the move (§4.1); the exception-type rule; what the tests are checked
against (never `packing` against `ut3_operations`' packer it replaces: my loops are the oracle; never the new checkers
against the old as the only evidence: the hand-written rule table is).

On the build (scripts in `k2/reviewer_tools/`, run with the `t3toolbox` environment and `PYTHONPATH=<tree>`):

| check | tool | today |
|---|---|---|
| the packers against dense loops; padding `+0`; `unpack(pack(v))`; canonical from junk (1e3, inf, nan); the refusals of §1; `form_of`'s containers | `k2_packers_dense.py [--jax]` | `--api old`: 4,860 / 4,560 checks pass; refusals printed |
| every public function traced under `jit` and eager on jax | `k2_under_jit.py` | needs `packing` |
| the rule in a sixth place, and the form rows | `k2_rule_table.py [--full-checker ...] [--form-error ...]` | old column 172 PASS |
| old checkers against new on `TestCheckers`' tables, type included | `k2_old_vs_new.py [--form-error ...]` | old verdicts reproduce the tests |
| the public surface: exactly the new names, annotation-only changes for the five functions | `k2_surface.py rec/head_6229d101.json` then `--diff` | recorded (scratch `rec/`) |
| the import graph: `packing` imports and the names it takes; acyclic; the non-uniform -> uniform edges | `k2_import_graph.py <tree>` | PASS; 30 edges baseline |
| reviewer 10's rule table still passes | `k1/reviewer_tools/r10_rule_table.py` | 1,308 PASS |

Plus, by hand: the suite unchanged but for the new tests (a `-v` tally against `6229d101`'s nodes, K1's last `-v` log
in `k1/reviewer_tools/r10_part5_suite_v.log.gz` was on K1's pre-squash tree; I will take my own if the orchestrator
gives me the turn); module doctests of `packing` and `common` pasted from a real run, the blank line before each
closing fence; Sphinx `-W` with the `TypeVar` and its docstring rendered (the napoleon trap); mutations of each new
guard in a scratch copy (`N` check, width checks, lead check, `W` agreement of the index, the bool dtype, the form
reads); the new test files on the floor environment (`tttt`, Python 3.9, numpy 1.22, jax 0.4.30), serially; the
signature columns and comments of the five re-annotated functions against their neighbours; `typ.Any` on every
signature K2 writes or changes, each with its reason.

## 7. Tools (kept in `k2/reviewer_tools/`)

`today_packers.py` (today's packers on the edge cases), `k2_packers_dense.py`, `k2_under_jit.py`, `k2_rule_table.py`,
`k2_old_vs_new.py`, `k2_surface.py` (wraps `k1/reviewer_tools/r10_surface.py`), `k2_import_graph.py` (uses
`tests/test_import_graph.py`). The stand-in module used to validate them, and the toy Sphinx build, are in my scratch
folder (`scratchpad/k2_reviewer/`), not kept.
