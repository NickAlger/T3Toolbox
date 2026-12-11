SIGN OFF

# K3 design review, round 2

Reviewer (Claude), 2026-12-01. This round covers `K3_DESIGN_NOTE.md` revision 1, `K3_DESIGN_RESPONSE_r1.md`,
`k3/prose_edits.md` §0, `k3/proto_edit.py` followed by `k3/proto_edit_r1.py`, `k3/red_proto_r1.txt` and
`k3/released_rows_v2026.5.0.txt`, against the rulings 96 to 98.

The prototype was rebuilt from both scripts on a `git archive 569baaa6` copy: `scratchpad/k3_reviewer/proto1/`. No
blocking or should-fix finding is left. Five minor findings remain, to be folded in during the build (§2).

## 1. What I checked, and what it showed

- **B1 as designed** (D13; prose rows R1 to R3, D2).
  - On `proto1`, every entries reader on the backend refuses each case with a `ValueError` naming the member:
    - members of two shapes, in either order (`(1,), (7,), (7,)` and `(7,), (7,), (1,)`);
    - a Python bool, a `np.bool_`, a float;
    - across the engine (`t3_entries`), `t3_entries_ambient_transpose`, `dense_entries`, `index_to_one_hot` and the
      dense reference (`sdef.z`).
  - The reference's own statement gives the same verdicts as `packing`'s on every case. A second statement there is
    right: the reference is the oracle, and its independence of the library is pinned by a test. If it shared the
    checker, its verdicts would coincide with what it checks.
  - `k3_refusals.py --mode k3 --jax`: 295 of 300 rows pass. The rest:
    - 3 rows: the old checkers still present (the prototype does not delete them; the design does);
    - 1 row: the batch's packed-`y` refusal, missing the `unpack_vectors` clause (the prototype keeps K2's message;
      prose row C2 adds the clause);
    - 1 OPEN row: `pack_batch` of a packed index. It is kept (D4), which I agree with.
  - `k3_dense_index.py --api new --jax`: PASS (15 SAME, 4 CAVEAT, 4 SUBSET, 4 BOTH-REFUSE; 74 method checks;
    `jit` on tuple indices).
  - `k3_values_witness.py`: the new form on `proto1` against the old form on `569baaa6`, 134 records, **0
    differences**.
- **B3 (lists of tracers).**
  - `jax.jit(lambda a: t3_entries(a, ([0, 1], [2, 3], [4, 5])))` is right on `proto1`.
  - A batch with a list member under `jit`: rebuilding it, `n_measurements` and `_W` all work.
  - **`take` fails** with `TracerArrayConversionError`. The prototype's `take` converts with `np.asarray(a)`
    (`proto1/.../fitting.py:313`). The design's `xnp.asarray(member)` is right if `xnp` is read off the members'
    leaves (minor 1).
- **S1** (D15, row C1). On `proto1`, K2's `TestCheckVectors::test_each_wrong_form_raises` is red in 2 subtests, only
  because the prototype's placeholder message does not match K2's regex (`vectors must be a tuple or a list.*got one
  array \(packed\)`). C1 keeps K2's words with a clause added, so the row passes with the real message. No K2 row
  changes its expectation.
- **Prose §0 against my table.** Every row of mine "for K3 to change" is answered, each with its exception and a
  message that names the fix where one exists (`tuple(index)`, `unpack_vectors`, the twin). My twelve open rows are
  settled:
  - the slice member: `ValueError` (R1/R3);
  - `dense_entries` takes the tuple;
  - `pack_batch` keeps a packed index;
  - the old call form runs.
- **The new measurement: 220 red nodes.** The five new ones are as classed:
  - the two `test_jets.TestCheckers` `check_data` tests are deleted with `check_data`. K2's `k2_old_vs_new.py` maps
    all 145 rows of `TestCheckers`' tables to `packing`'s checkers, against `test_packing.py`'s `TestCheckData` /
    `TestCheckVectors` / `TestCheckIndex` (131 same, 8 change only the exception type for a wrong container, 3 flip
    by design, 3 have no counterpart: the `kind` argument): PASS on today's tree;
  - `test_sampling_graph`'s held-variable row is S4's planned change;
  - `TestCheckVectors` is the placeholder message;
  - `test_sampling_definitions`' import pin is the reference's.
- **§3.12.** It is rebuilt from `released_rows.py` on `v2026.5.0`. The old-form tuple row is my run (S5): `AttributeError:
  'tuple' object has no attribute 'shape'`, confirmed. `t3_*` on `ux.data` gives `ValueError: too many values to
  unpack`.
- **Part T, then part A** (§7.1, decision 98). Sound.
  - What cannot go in part T is stated, and is a run (`partT_RED_ON_OLD.txt`).
  - The four idioms are named. Keeping an index shared by both layers as an array, wrapped at the ragged calls, saves
    K4 and K5 a second conversion.
  - S2's audit (§5.2: the counts, the normalized lines, coverage beyond the red list, subtest counts) matches my
    `k3_conversion_audit.py`.
- **D13 to D17:** agree.

## 2. Minor findings (fold into the build; no further design round)

1. **`take` of a ragged index under `jit`:** `xnp` must be read off the members' leaves, as in D14. The prototype's
   `np.asarray(member)` fails on a list of traced scalars (measured). Add a row: a batch with a list member, `take`
   under `jit`.
2. **A false sentence in the response.** S1's answer says "none of `test_packing.py` is red on the revised prototype".
   `red_proto_r1.txt` lists 4 red nodes there:
   - the rule table's index arrays (part T or A converts them);
   - D12's scan;
   - the placeholder message;
   - the library's `z` at one sample, through an index array.

   All have explained causes; correct the sentence in the handover.
3. **Leftover lines in the note.** Rows of revision 0's table remain after §3.12's last sentence ("Not released, so no
   user: ..."), from `---|---|` on. Delete them.
4. **An overclaim in part T's evidence.** "A converted test that passes on the old library and on the new has not been
   weakened into passing" claims more than it shows. Passing on both says nothing of what is tested. The evidence is
   the counts, the audit and the bite. Part T is the clean place to measure the bite: the library is identical, so a
   node that stops killing a mutant of untouched code lost it through its conversion alone. I will run `k3_mutants.py`
   on `569baaa6`'s tests against part T's tests on the same library.
5. **The recording shim of §5.2 item 3 must report its coverage** (the nodes it saw against the suite's count). My
   witness lost its wrappers under xdist partway: it saw 100 of 215 red nodes. Run it at `-n 0` per file, or wrap by
   function rather than by module attribute.

## 3. What each part's review must check first

**Part T** (the tests on the unchanged library):
1. A `-v` suite on `569baaa6`'s library with part T's tests: green apart from the recorded `partT_RED_ON_OLD.txt`
   nodes, moved to part A.
2. The tally against `k2/k2_suite_v.log.gz`: every converted node keeps its subtest count.
3. `k3_mutants.py` (`SHARED` M1 to M6) on `569baaa6`'s tests and on part T's, the same library, compared with
   `--compare`: no lost kill.
4. `k3_conversion_audit.py` against the designer's audit; read every non-MECHANICAL line, IDIOM and EXPECT pair.
5. The coverage of the shim (minor 5); the two green array-index nodes handled.

**Part A** (the library):
1. `k3_refusals.py --mode k3 --jax`: every row PASS, including the three deletions and C2's clause.
2. `k3_dense_index.py --api new --jax`: PASS.
3. `k3_values_witness.py --form new` against `k3/reviewer_tools/records_569baaa6/values_witness_old_form.json`:
   0 differences.
4. The prose of §5 and B7 against the built text; every message against prose §0, word for word.
5. Minor 1's `take` row; `_require_layout`'s twin names against `__all__`.
6. The full gate, the slow tier, the floor runs. The scan (`k3_scan.py`) with no ARRAY site on the ragged layer and
   no OLD site outside `packing` and the uniform frontend.
7. K3's own mutants (fill `K3_MUTANTS` in `k3_mutants.py` from the built text).
