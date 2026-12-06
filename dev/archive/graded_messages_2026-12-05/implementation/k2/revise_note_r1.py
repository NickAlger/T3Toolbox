import pathlib
n = pathlib.Path('K2_DESIGN_NOTE.md'); t = n.read_text()
def sub(o, new, count=1):
    global t
    assert t.count(o) == count, (t.count(o), o[:90]); t = t.replace(o, new)

sub("""Implementer, 2026-12-01, on `graded-messages` at `6229d101` (K1 squashed; the tree clean). Plan phase:""",
"""Implementer, 2026-12-01, on `graded-messages` at `6229d101` (K1 squashed; the tree clean).

**Revision 1** (after `K2_DESIGN_REVIEW_r1.md` and the orchestrator's rulings; answers in `K2_DESIGN_RESPONSE_r1.md`):
O1 to O5 ruled and folded in (§9); the first parameters are `vectors` (`pack_vectors`, `check_vectors`), `sample`
(the data checkers' second), `y` and `full_weight` (§2.3); the checkers and `pack_vectors` require array members (a
`TypeError` otherwise, finding 2); `check_probe_data` states that it is `y`'s checker and no checker is exact for `z`,
`r`, `c` (finding 3); D1 is the rule of the sampling layer (ruled) and `affine_jet`'s mixed forms become a `TypeError`
in K2 (ruled); the union alias's case is recounted (17 lasting users, the steps take `RaggedOrPacked`; finding 1) and
the design assumes no alias until the maintainer answers; §4's table gains the core's mode-leading acceptance (K3) and
keeps the block weight's two statements on K5's list; P19's upgrade-note list (§7); the minor findings (response).

Plan phase:""")

sub("""| 3. `RaggedOrPacked` | as ruled, in `common.py` after `NDArray`, in `__all__`; on the five functions; Sphinx builds clean with it under `-W` (trial: 0 warnings, §5.3); a docstring literal, its first line without a colon |
| 4. the union alias (the maintainer's) | worth a name: it survives K5 on the batch, the engine and its steps; `typ.Union[typ.Sequence[NDArray], NDArray]`; name candidates in §5.4, recommended `RaggedOrPackedUnion` |""",
"""| 3. `RaggedOrPacked` | as ruled, in `common.py` after `NDArray`, in `__all__`; on the five functions; Sphinx builds clean with it under `-W` (trial: 0 warnings, §5.3); a docstring literal, its first line without a colon |
| 4. the union alias (the maintainer's) | worth a name: about 17 lasting users (the batch, the engine, three privates), where a `TypeVar` cannot go; `typ.Union[typ.Sequence[NDArray], NDArray]`; name candidates in §5.4, recommended `RaggedOrPackedUnion`. Until he answers K2 assumes no alias (ruled) |""")
sub("""| 1. the full weight's public checker | three,""", """| 1. the full weight's public checker | **ruled: accepted.** Three,""")
sub("""| 2. where the rule lives | move the rule core""", """| 2. where the rule lives | **ruled: accepted.** Move the rule core""")
sub("""| 5. the eight texts | the six of `jets`""", """| 5. the eight texts | **ruled (O4): accepted.** The six of `jets`""")

# §1 table
sub("""| `backend/packing.py` (new) | the module: `form_of`; `pack_vectors`, `unpack_vectors`, `pack_index`, `unpack_index`; the eight (or five) checkers;""",
    """| `backend/packing.py` (new) | the module: `form_of`; `pack_vectors`, `unpack_vectors`, `pack_index`, `unpack_index`; the eight checkers;""")
sub("""`_index_member`, `_require_index_members`, `_require_input_jets` (a copy of `jets`' with `TypeError`s for containers, §4), `_require_ragged_sample`, `_check_data`.""",
    """`_read_stack`, `_index_member`, `_require_index_members`, `_require_input_jets` (a copy of `jets`' with `TypeError`s for containers and non-array members, §4), `_require_ragged_sample`, `_check_data`.""")
sub("""| `backend/jets.py` | imports `packing`; `_check_against_z` deleted (moved), its one call repointed; `affine_jet` and `probe_data_metric` annotated; `affine_jet`'s `m == 0` returns a tuple for a sequence; the six texts and two doctest imports name `packing`. |""",
    """| `backend/jets.py` | imports `packing`; `_check_against_z` deleted (moved), its one call repointed; `affine_jet` and `probe_data_metric` annotated; `affine_jet`'s `m == 0` returns a tuple for a sequence, and a direction in the other form than `ww` is a `TypeError` (a count or a shape still a `ValueError`); the six texts and two doctest imports name `packing`. |""")

# §2.1
sub("""**The module's rule of errors (D1).** A wrong container is a `TypeError`: a packed array where the ragged form is due
(the checkers, the packers) or a tuple or a list where one array is due (the unpackers; apply and entries data; a
member of a per-mode object); an `N`, `len_P` or mode size that is not an integer.""",
"""**The rule of errors (D1, ruled for the whole sampling layer).** A wrong container is a `TypeError`: a packed array
where the ragged form is due (the checkers, the packers) or a tuple or a list where one array is due (the unpackers);
**any object that is not a numpy or jax array where one array is due** (a member of the input jets or of a probe
object; an apply or entries `y` or full weight; finding 2: an object whose `.shape` attribute is not its array's is
refused, since numpy reads `np.shape` off that attribute); an `N`, `len_P`, mode size or `stack_shape` that is not an
integer, a tuple or a list of integers. Index members are exempt: ints and lists are legal there (ruling 4).""")
sub("""| `pack_vectors(vectors, N=None, len_P=0)` | an array (`TypeError`: packed already); a member that is a tuple or a list (`TypeError`);""",
    """| `pack_vectors(vectors, N=None, len_P=0)` | an array (`TypeError`: packed already); a member that is not an array (`TypeError`);""")
sub("""| `check_vectors(ww, order, shape)` | as `jets.check_sample` for probe and apply (`_require_input_jets`, same messages), but a packed array and a member that is a tuple or a list are `TypeError`s |""",
    """| `check_vectors(vectors, order, shape)` | as `jets.check_sample` for probe and apply (`_require_input_jets`, the same words with `vectors` for `ww`), but a packed array, a member that is not an array and a `shape` that is not a tuple or a list are `TypeError`s |""")
sub("""| `check_{probe,apply}_data(y, sample, order, stack_shape=())`, `check_entries_data(y, index, stack_shape=())` | a packed sample or index (`TypeError`: its widths are lost); a probe `y` not a tuple or a list, a probe mode or an apply/entries `y` that is a tuple or a list (`TypeError`);""",
    """| `check_{probe,apply}_data(y, sample, order, stack_shape=())`, `check_entries_data(y, index, stack_shape=())` | a packed sample or index (`TypeError`: for probe its widths are lost; for apply and entries only `W` is read, which survives packing, so there it is the module's one-form rule, and the docstrings say so); a probe `y` not a tuple or a list, a probe mode or an apply/entries `y` that is not an array, a `stack_shape` that is not a tuple of integers (`TypeError`);""")

# §2.2 messages
sub("""The checkers' messages name what is wrong in the terms of the caller's objects (`ww[2] has the mode size 9; expected
N_2 = 6`; `the data y of the probe kind (mode 0) has shape ...`), without a function prefix: from K3 the ragged
frontend methods call them, and a user of `x.probe(ww)` should read `ww[2]`, not a backend name (D2).""",
"""The checkers' messages name what is wrong in the terms of their own parameters (`vectors[2] has the mode size 9;
expected N_2 = 6`; `shape is a tuple or a list of integers`; `the data y of the probe kind (mode 0) has shape ...`),
without a function prefix (D2). One exception, kept on purpose: a bad jet shape is reported by the library's one
reader of jet shapes, `contractions._read_order`, whose message names its caller (`check_vectors: order is the jet
shape, ...`) as it does everywhere in the library; a second wording for the one argument would be worse.""")

# §2.3
old23 = t[t.index("### 2.3 The first parameters (O3, for the orchestrator)"):t.index("---\n\n## 3. Decision 1")]
sub(old23, """### 2.3 The names of the arguments (O3, ruled)

**One object, one name, in the module.** `pack_vectors(vectors, ...)` and `check_vectors(vectors, order, shape)` keep
the plan's `vectors` (it is in their names, and the packer serves `y` and a full weight too). Where a checker takes the
sample to read `W` and the widths off it, the argument is `sample` (as in the engine and the batch); the entries
checkers' is `index`. The checked object is named for what it is: `y` in `check_*_data`, `full_weight` in
`check_*_full_weight`. The tuple of mode sizes keeps the plan's two words, `shape` in the checkers (the target
tensor's shape) and `mode_sizes` in `unpack_vectors` (what a packed object was packed from); the module docstring says
once that they are the same tuple seen from two sides.

""")

# §3 K reason (finding 3)
sub("""**An object with a stack of directions `K`** (`Jp`, a stack of residuals): no checker. These are outputs, made by the
engine on the frame's own layer; a user does not prepare them ragged before packing, which is the only moment the
module's checkers serve. The data checkers' docstrings say what they check is of the type of `z` with no `K`.""",
"""**`z`, `r`, `c`, and objects with a stack of directions `K`** (`Jp`, a stack of residuals): no public checker (ruled).
Not because a user never makes them (a custom loss computes `c` itself, plan §4.1) but because the engine checks them
exactly where it takes them (a held `c` or `Jp` by `_check_form`, on every call). `check_probe_data` is `y`'s checker
and lets a `C` axis be 1, so it would be looser than the engine for them (measured by the reviewer: a `c` with a `C`
of 1 passes it and `probe_corewise_transpose` refuses it); its docstring says so plainly (prose §1, finding 3).""")

# §4 table rows
sub("""| the rule core `_check_against_z` | moved to `packing` | its callers: the new checkers, the batch's `check` (composed of them), the oracle | | the engine's `_check_y`, `_check_full_weight` replaced by it (messages change) |""",
    """| the rule core `_check_against_z` | moved to `packing`, verbatim | its callers: the new checkers, the batch's `check` (composed of them), the oracle. **Its acceptance of a probe object as one array with the mode axis first** (against the module's definition; the new checkers refuse it before the core, but the batch's `check` and the oracle reach it) **ends here**, when the ragged layer stops accepting a mode-leading array and the oracle's uniform path passes a packed object whole | | the engine's `_check_y`, `_check_full_weight` replaced by it (messages change) |""")
sub("""| `_read_block_weight` | stays in `jets` | the batch's `check` keeps it | | the engine's `_check_block_weight` may become it |""",
    """| the block weight's rule (`jets._read_block_weight`, `sampling_variables._check_block_weight`) | both stay | the batch's `check` keeps `_read_block_weight` | | **on K5's list:** the two statements become one (the engine's may call `_read_block_weight`) |""")
sub("""| `pack_vectors`, `unpack_vectors` | defined in `packing`; `ut3_operations` re-exports both |""",
    """| `pack_vectors`, `unpack_vectors` | defined in `packing`; `ut3_operations` re-exports both (no new code or text names the old path from K2 on; autoapi does not document a re-export, so a `:py:` role to the old path resolves to nothing, silently: the build greps that none is left) |""")
sub("""| `ut3_sampling.Vectors` | stays | | | goes (plan §3.3) |""",
    """| `ut3_sampling.Vectors` | stays | | | goes (plan §3.3) |
| `affine_jet`'s exception for mixed forms | a `TypeError` (D1, ruled) | | | |""")

# §5.2 affine row
sub("""with no direction `tuple(ww)` for a sequence, the array itself when packed; mixed forms a `ValueError` (today's; its type is ruling 53's, K3 or K7) |""",
    """with no direction `tuple(ww)` for a sequence, the array itself when packed; a direction in the other form than `ww` a `TypeError` (ruled; today a `ValueError`), a count or a shape a `ValueError` |""")
sub("""alone: two calls, both in `tests/test_sampling_definitions.py` (`:2175` a list, the assertion changes; `:2190` an
array, unchanged).""", """alone: in the tests, `tests/test_sampling_definitions.py:2175` (a list: the assertion changes), `:2190` (an array:
unchanged) and `tests/test_engine_data_space.py:91` (wraps the result in `list(...)`: unchanged).""")

# §5.4 counts
sub("""**What it is for.** `RaggedOrPacked` says "the form in is the form out". Many objects are held in either form and
nothing is returned in it: the batch's `sample`, `y`, `full_weight`; the engine's `sample`, `y`, `full_weight` (the
frame's layer decides which); the steps' arguments; the private checkers' `value`; `form_of`'s argument.""",
"""**What it is for.** `RaggedOrPacked` says "the form in is the form out", and fits wherever two or more per-mode
arguments co-vary or the result is in the argument's form. The alias is for objects held in either form, alone, with
nothing returned in it: the batch's `sample`, `y`, `full_weight`; the engine's and `computed_names`' (kind-generic: an
apply `y` is one array beside a ragged sample, so the engine's arguments do not co-vary); the private checkers'
`value`; `form_of`'s argument.""")
old_surv = t[t.index("**Does it survive K3 and K5?**"):t.index("**Name candidates**")]
sub(old_surv, """**Does it survive K3 and K5?** Yes, on the kind-generic and layer-generic holders: the ragged functions take
sequences only after K3 (`typ.Sequence[NDArray]`) and the uniform twins arrays only after K5 (`NDArray`), but the
backend batch holds either form for good (ragged, or packed by `pack_batch`), and so do the engine (exempt from G3 and
generic over the layer), `computed_names`, the oracle's private helpers and `form_of`. By K1's table
(`k2/sites_6229d101.md` §E, rerun with the reviewer's correction; the 67 `typ.Any`s on the signatures K1 touched):
**17 would take the alias** (the batch's 6, the engine's 9 with `computed_names` and its three checkers, `_check_data_space`'s
`value`, the moved core's `value`); **24 take `RaggedOrPacked`** (3 in K2, `probe_data_metric`'s; the steps' 15, whose
per-mode arguments co-vary within a call and whose results are in their form, in K5; the batch's `data_metric` `r` and
return, `_take_data_space`'s `value` and return, `_probe_pairs`' `r` and `full_weight`); 4 are deleted with
`check_data` in K3; 22 are not forms (duck-typed batches, pytrees of the caller's, `sampling_variables`' return).

**One object the type does not describe:** the ragged entries index, whose members may be Python ints or (nested)
lists as well as arrays (ruling 4). Where the alias annotates the batch's `sample` (or the engine's), an entries index
is in it only up to its members; the shape comment says so ("index^d: len=d, elm_shape=W, int; a member may be an int
or a list"), as `pack_index`'s and `check_index`'s comments do under `typ.Sequence[NDArray]`. Writing
`typ.Sequence[typ.Any]` for that one object would lose the arrays' case for the sample of probe and apply.

**Until he answers, the design assumes no alias** (ruled): K2 writes the `Union` out on `form_of` and leaves the moved
core's `typ.Any`. The alias is annotation only, so adding it later, in any slice or in the audit after K7, costs
nothing.

""")

# §6.1 additions
sub("""Refusals: each row of §2.1 with its type and words, the old message of the lead kept.""",
    """Refusals: each row of §2.1 with its type and words, the old message of the lead kept;
  a member that is not an array (an object with a `.shape` attribute of its own, finding 2; a nested list; a float).""")
sub("""  that become `TypeError`s (the packed array, the nested member), listed by name; the trap of a forgotten jet shape
  passes (`:647`); a bad jet shape (`:669`).""",
    """  that become `TypeError`s (the packed array, the nested member; the reviewer's `k2_old_vs_new.py` counts 8 rows that
  change type across the old tables and 3 reversed by design, each to be listed in the test), with the words now
  naming `vectors`; the trap of a forgotten jet shape passes (`:647`); a bad jet shape (`:669`); a member that is not
  an array (an object with its own `.shape`, a Python float); `shape` given as an array (`TypeError`).""")
sub("""  only) where it passed or failed by shape; a tuple apply `y` a `TypeError`. Plus a packed sample refused, a count of
  modes other than the sample's, a mode given as a list.""",
    """  only) where it passed or failed by shape; a tuple apply `y` a `TypeError`. Plus a packed sample refused, a count of
  modes other than the sample's, a mode given as a list, a mode or an apply `y` that is an object with its own
  `.shape` (finding 2), `stack_shape=2`; and **the stated limit**: `check_probe_data` passes a `c` (of the type of `z`)
  whose `C` axis is 1, which the engine refuses as a held `c` (finding 3; a pin of the docstring's sentence).""")
sub("""- **`TestRaggedOrPacked`**: the joiners and `affine_jet` give a tuple for lists (both branches of `xcat` with an empty
  side; `affine_jet` with no direction), the array for arrays; mixed forms raise. (Behaviour, not annotations.)""",
    """- **`TestRaggedOrPacked`**: the joiners and `affine_jet` give a tuple for lists (both branches of `xcat` with an empty
  side; `affine_jet` with no direction), the array for arrays; mixed forms raise a `TypeError` (`xcat`, `xappend`,
  `xprepend`, `affine_jet` both ways). (Behaviour, not annotations.)""")
# §6.2
sub("""- `tests/test_sampling_definitions.py:2175`: `assertIs(self.ww, jets.affine_jet(self.ww))` becomes a tuple whose
  members are `self.ww`'s, each `assertIs` (D11).""",
    """- `tests/test_sampling_definitions.py:2175`: `assertIs(self.ww, jets.affine_jet(self.ww))` becomes a tuple whose
  members are `self.ww`'s, each `assertIs` (D11). `:2201`: `assertRaisesRegex(ValueError, 'affine_jet: direction 0
  must be packed')` becomes a `TypeError` (ruled), and one row is added beside it for the other side (an array
  direction beside a ragged `ww`, a `TypeError`).""")
sub("""Nothing else in the suite changes: the re-exported names are the same functions, with the old message a test matches.""",
    """Nothing else in the suite changes: the re-exported names are the same functions, with the old message a test matches.
Measured on the revised prototype: the touched files (`test_jets`, `test_import_graph`, `test_data_metric`,
`test_least_squares_oracle`, `test_oracle_data_space`, `test_sampling_uniform`, `test_sampling_definitions::
TestInputJets`) give **3 failed, 110 passed, 4,062 subtests**, the three failures exactly the three planned edits
(the `jets` import pin, `:2175`, `:2201`).""")
# §6.3
sub("""`xcat` returns `y` on an empty `x`; `affine_jet` returns `ww` at `m = 0`.""",
    """`xcat` returns `y` on an empty `x`; `affine_jet` returns `ww` at `m = 0`; the array-member check dropped (in
`_require_input_jets`, in `_check_data`, in `pack_vectors`, each its own mutant); `affine_jet`'s mixed-form refusal
back to a `ValueError`.""")
# §7 evidence
sub("""6. The handover, with the `typ.Any`s left on the signatures K2 touched""",
    """6. **The grep of the old path**: no `:py:` role (and no new text or code) names `ut3_operations.pack_vectors` or
   `ut3_operations.unpack_vectors` in `t3toolbox/` or `docs/`: autoapi does not document a re-export, so such a role
   would resolve to nothing, silently, under `-W` too. The gate's Sphinx run is the first with the re-export and the
   real module (the trial had a stub).
7. The handover, with the `typ.Any`s left on the signatures K2 touched""")
sub("""The slow tier is not run (K2 does not touch the optimizers' path; plan §8 names K0, K1, K4, K5).""",
    """The slow tier is not run (K2 does not touch the optimizers' path; plan §8 names K0, K1, K4, K5).

**For P19's upgrade note** (recorded in K2's handover, as K1 recorded `flat_draw`): `ut3_operations.pack_vectors` and
`unpack_vectors` were public in 2026.5.0 with these parameter names. Through the re-export they gain K2's renamed
parameters (`vectors`; `packed`, `mode_sizes`) and stricter refusals (an empty sequence, a non-array member, an `N`
below a width, a size list of another length, a size above `N`), and K5 deletes the two names from `ut3_operations`.
`affine_jet` (not released: `jets` is new on this branch) needs no line.""")
# §8 decisions
sub("""- **D1. One rule of errors for the module:** `TypeError` for a container, `ValueError` for a count, shape, size or
  dtype (§2.1). It is the plan's frontend rule (§4.1), the metrics' and the engine's block weight's; ruling 53 asked
  for one rule across the layer, and the new module is where the layer's checkers will live from K3.""",
    """- **D1. One rule of errors** (**ruled by the orchestrator for the whole sampling layer**): `TypeError` for a
  container, `ValueError` for a count, shape, size or dtype (§2.1); stated in the module docstring. K2's module follows
  it, and so does `affine_jet`'s mixed-form refusal (ruled); the old checkers keep theirs until K3 deletes them; K3
  carries it to the frontend's calls.""")
sub("""- **D2. Checker messages without a function prefix,** in the caller's terms (§2.2); packers and unpackers prefixed.""",
    """- **D2. Checker messages without a function prefix,** in the terms of their own parameters (§2.2); packers and
  unpackers prefixed; the jet shape's reader keeps its library-wide message.""")
sub("""- **D4. Input-jet members are strict** (a tuple or a list member is a `TypeError`, as `check_sample` refused it);
  **index members may be ints or lists** (ruling 4).""",
    """- **D4. Members are arrays** (a numpy or jax array, `is_ndarray`; anything else a `TypeError`: finding 2) in the
  input jets, in a probe object and for an apply or entries `y` or full weight, in the checkers and in `pack_vectors`;
  **index members may be ints or lists** (ruling 4).""")
sub("""- **D9. The data checkers require a ragged sample** (`TypeError`: the widths are read off it) and check `y`'s count
  against it; an empty sample is a `ValueError`.""",
    """- **D9. The data checkers require a ragged sample** (`TypeError`) and check `y`'s count against it; an empty sample
  is a `ValueError`. For probe it is a necessity (the widths are read off it); for apply and entries only `W` is read,
  which survives packing, so there it is the module's one-form rule, and their docstrings say so.
- **D14. `shape` and `stack_shape` are a tuple or a list of integers;** an array is refused (`TypeError`): the sizes
  are static structure, and a jax array of them may be traced. `jets.check_sample` accepted a numpy array as `shape`;
  `x.shape` and `frame_shape` are tuples, so no caller in the library passes one.""")
# §9
old9 = t[t.index("## 9. Open points"):t.index("What I ran (all in scratch")]
sub(old9, """## 9. Open points, as ruled (2026-12-01)

- **O1** (decision 1): three full-weight checkers; none for `z`, `r`, `c` or `K`; none for the block weight. **Accepted.**
- **O2** (decision 2): the rule core moves into `packing` in K2, verbatim. **Accepted**, with the two rows of §4's
  table (the core's mode-leading acceptance ends in K3; the block weight's two statements stay on K5's list).
- **O3**: `y` and `full_weight` accepted; `ww` **not**: `vectors` stays, `sample` is the data checkers' second
  argument, `shape` and `mode_sizes` keep the plan's places, one sentence in the module docstring (§2.3).
- **O4** (decision 5): the re-export until K5. **Accepted**, with the grep of §7 step 6.
- **O5**: the `TypeVar`'s constraint stays `typ.Tuple[NDArray, ...]`. **Accepted.**
- **D1** ruled for the layer; `affine_jet`'s mixed forms a `TypeError` in K2 (ruled); D9 stated as the reviewer put it.

For the maintainer (through the orchestrator, who has put it to him): **O6**, whether to name the union alias and
what to call it (§5.4, recounted: 17 lasting users; recommended `RaggedOrPackedUnion`). Until he answers, no alias.

""")
n.write_text(t)
print('note revised')
