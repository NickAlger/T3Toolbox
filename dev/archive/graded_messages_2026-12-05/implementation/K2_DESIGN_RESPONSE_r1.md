# K2 design, response to round 1

Implementer, 2026-12-01. To `K2_DESIGN_REVIEW_r1.md` (NOT YET: no blocking finding, three should-fix) and the
orchestrator's rulings of the same day. Revised: `K2_DESIGN_NOTE.md` (revision 1, its banner lists the changes),
`k2/prose_edits.md` (revision 1), `k2/packing_draft.py`, `k2/proto_edit.py` (now copies the draft and makes
`affine_jet`'s change), `k2/k2_sites.py` (the classing of §E) with its record `k2/sites_6229d101.md`,
`k2/signatures_draft.txt`, `k2/proto_code_diff.txt`. The edits to the draft are a script, `k2/revise_r1.py` (already
applied; do not rerun).

**Checked on the rebuilt prototype** (`git archive 6229d101` + `k2/proto_edit.py`): the module doctests of the seven
touched modules pass; the rule table through `packing` and the engine, 172 cases, PASS; K1's `r10_rule_table.py`,
1,308 verdicts, PASS; the member-type refusals by a script (an object with its own `.shape` refused as a `TypeError` by
`check_vectors`, `check_probe_data`, `check_apply_data`, `pack_vectors`; `shape` as an array; `stack_shape=2`;
`affine_jet`'s mixed forms); the touched test files: 3 failed, 110 passed, 4,062 subtests, the three failures exactly
the three planned edits (the `jets` import pin; `test_sampling_definitions.py:2175` and `:2201`).

## The orchestrator's rulings, folded in

- **O1, O2, O4, O5 accepted**: the note says so in §0 and §9. O2's two additions are in §4's table: the moved core's
  acceptance of a mode-leading probe array ends in K3; the block weight's two statements are on K5's list. O4's
  addition: §4's table and §7 step 6 (the grep of the old path; autoapi does not document a re-export).
- **O3**: `vectors` stays in `pack_vectors` and `check_vectors` (the draft's `ww` is renamed back, and `check_vectors`'
  messages now say `vectors[i]`); the data checkers' second argument is `sample` (the entries ones' `index`); `y` and
  `full_weight` name the checked objects; `shape` in the checkers and `mode_sizes` in `unpack_vectors`, with one
  sentence in the module docstring that they are the same tuple from two sides (note §2.3).
- **D1 ruled for the sampling layer**: stated in the module docstring ("the rule of the sampling layer") and in note §2.1
  and §8.
- **`affine_jet`'s mixed forms a `TypeError` in K2**: prose §2.2 (e) (the code, before and after, and its `Raises`),
  note §1, §4, §5.2, §6.1, §6.2 (`:2201` becomes a `TypeError`, one row added for the other side), §6.3 (a mutant).
- **D9's wording**: the apply and entries data checkers say that only `W` is read off the sample, which survives
  packing, and that the ragged form is the module's one-form rule there (draft; note §2.1, §8).
- **The union alias**: until the maintainer answers, none: `form_of` writes the `Union` out, the moved core keeps its
  `typ.Any`; note §5.4 says so.

## The findings

1. **Accepted.** §5.4 recounted with the classing corrected in `k2_sites.py` (rerun): **17** would take the alias (the
   batch's 6; the engine, `computed_names` and the engine's three checkers, 9; `_check_data_space`'s and the moved
   core's `value`); **24** take `RaggedOrPacked` (the 3 of K2; the steps' 15, whose per-mode arguments co-vary and whose
   results are in their form; the batch's `data_metric`, `_take_data_space`'s `value` and return, `_probe_pairs`' two,
   which co-vary too, a point beyond the review's); 4 deleted in K3; 22 not forms. The sentence on the entries index is
   added: its members may be ints or lists, which `Sequence[NDArray]` does not describe; the shape comment carries it, as
   it does for `pack_index` and `check_index`, and `Sequence[Any]` would lose the arrays' case for the other kinds'
   sample. "Annotation only, so it can land at any time" is said.
2. **Accepted.** Every member of the input jets and of a probe object, and an apply or entries `y` or full weight, must
   be a numpy or jax array (`is_ndarray`), a `TypeError` otherwise, in the checkers and also in `pack_vectors` (it used
   `v.shape` on its members before, so an array was always meant; refusing by type is better than failing on the axis
   count). Index members stay exempt. Test rows in note §6.1 (for each checker and the packer), mutants in §6.3 (one per
   site).
3. **Accepted.** `check_probe_data`'s paragraph now reads: "It is ``y``'s checker. A full weight has its own
   (:py:func:`check_probe_full_weight`); ``z``, a residual ``r`` and a ``c`` have no public checker: they are exact on
   ``C``, which this one lets be 1, and the sampling engine checks them exactly where it takes them (a held ``c`` on
   every call)." The note's §3 reason is replaced by the engine's check, as you put it. A test row pins the stated
   limit (a `c` with a `C` of 1 passes `check_probe_data`; the engine refuses it as a held `c`).
4. **Accepted, with one exception kept.** `_read_sizes` takes the parameter's name for its message (`shape is a tuple
   or a list of integers ...` in the checkers, `unpack_vectors: mode_sizes ...` in the unpacker), no prefix in the
   checkers. The jet shape keeps the library's one reader, `contractions._read_order`, whose message names its caller
   (`check_vectors: order is the jet shape, ...`) everywhere in the library; a second wording for the one argument would
   be worse (note §2.2). A numpy array as `shape` is refused, now said and argued (D14: the sizes are static, a jax
   array of them may be traced; `x.shape` and `frame_shape` are tuples, and no library caller passes an array).
5. **Accepted as ruled** (O3): `vectors`, `sample`, `index`, `y`, `full_weight`, `shape`, `mode_sizes`; one object, one
   name in each role, the sizes' two names explained once.
6. **Accepted.** The grep is §7 step 6; "no new code or text names the old path from K2 on" is in §4's table for the
   handover; the released names go on P19's upgrade-note list (note §7, after the gate): the renamed parameters, the
   stricter refusals through the re-export, K5's deletion.
7. **Accepted** (both rows, §4).
8. **Ruled and done** (above).
9. **Ruled** (above).
10. **Nits, all taken.** `stack_shape=2` is a `TypeError` naming the argument (`_read_stack`); `_index_member`'s unused
    parameters are gone; `check_vectors`' docstring no longer links the private `_read_order` (it says "the library's
    one reader of it"); the core's docstring in the draft is a placeholder that prose §2.4 replaces (the build's
    reviewer checks it; noted in the carry-over).

## For round 2

The revised draft is `k2/packing_draft.py` as it stands; `k2/proto_edit.py TREE` on a `git archive 6229d101` of
`t3toolbox/` and `tests/` rebuilds the prototype your tools ran on. Your `k2_old_vs_new.py` rows for `check_vectors`
now read `vectors[i]` where the old said `ww[i]`: the words, not the verdicts, changed.
