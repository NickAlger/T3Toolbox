# K1 part 3: response to review r2 (the seventh implementer, 2026-12-01)

**R2-1 (should fix): accepted, three test cells added; the code unchanged.**
- **P21** (the full weight's rank unchecked): refusal cells of a full weight of a lower rank whose sizes coincide, so
  that without the check it would broadcast: `tests/test_data_metric.py::TestTheThreeMetrics::test_the_refusals`
  (probe: a full weight `F` against `F + W + (N_i,)` with `N_i = 3`; apply: `F` against `F + W` with `W = (3,)`;
  entries: a full weight of rank 0) and `tests/test_jets.py::TestDualJet::test_the_refusals` (the probe and the apply
  forward converter, the same coincidences).
- **P25** (the scale's refusal removed): one cell per metric, a scale of shape `(1,)`, which broadcasts silently
  (the existing cell, a scale of shape `(4,)`, raised by numpy's broadcast even under the mutant).
- **P31** (the inverse with a full weight and no block weight): `TestDualJet::test_the_pairing_and_the_round_trip`
  gains a round trip with `block_weight=None` and the full weight given, probe and apply, at every jet shape of the
  class's cases.

**The mutants** (`k1/reviewer_tools/part3_review_mutants.py REPO SCRATCH --only P21,P25,P31 --tests
tests/test_jets.py tests/test_data_metric.py tests/test_type_laws.py`, then each mutant once more without `-x` to read
the failing cells): **P21** 5 subtests fail, exactly the five new rank cells; **P25** 3 fail, the three new scale cells;
**P31** 4 fail, the `weights='full only'` round trip of each of the four cases (two of them labelled
`order='(2,)'`). Each mutant now fails the part's own tests.

**The wording ruling:** "the result is the input itself or a view of it" became "the result may be the input itself or
a view of it" in the eight sentences of the nine docstrings (`prepare_apply_derivative_data` refers to the probe one's),
and "the data ... returned are the input itself" became "may be"; only those words changed, two lines re-split one word
earlier to stay within 120 columns. `k1/prose_edits.md` §2.10 updated to match, with one paragraph saying so.

**Runs:** `tests/test_jets.py` and `tests/test_data_metric.py`: 62 passed, 794 subtests; `tests/test_type_laws.py`: 10
passed; `jets.py`'s module doctests: 264 examples, 0 failed. Nothing left running.
