SIGN OFF

# K5 part T: review, round 1

Reviewer 2 of K5 (Claude), 2026-12-03, evening. Under review: the uncommitted diff of `tests/` on `k5-wip` (`HEAD`
`8b29b96d`, whose `t3toolbox/` and `tests/` are K4's `614676f9`: `git diff 614676f9 HEAD --stat -- t3toolbox tests docs
examples` is empty). The diff covers 22 files, with 190 lines added and 101 removed; `git diff HEAD -- tests` has md5
`4f144bc8...`. `git diff HEAD -- t3toolbox docs examples` is empty. Plan: `k5/REVIEWER2_PLAN.md`.

**Reproduction, checked first.** `TREE=<dir> k5/steps/remake.sh` with the 20 `T_*` steps in the handover's order
gives the working tree's `tests/` exactly (`diff -r -x __pycache__`: identical, before R1 and after it) and `HEAD`'s
`t3toolbox/`. The two trees I ran:
- `base/` is `git archive HEAD`;
- `T/` is that remake.

**Verdict: SIGN OFF.** Part T can be committed as it stands, and parts S and R built on it. The checks below show:
- every node keeps its outcome and its labelled subtests, the five new nodes apart;
- every value the tests make the uniform backend compute is the same on the real modes; the seven nodes that are not
  SAME are explained, and none is a value change;
- no node now raises from a different check;
- what still hands the uniform backend a ragged object, a packed batch, ragged scales or a deleted name is exactly on
  the left list;
- no unit lost an assertion, a subTest, a literal case or an exception type;
- no mutant lost a kill on a path K5 keeps.

There is no blocking and no should-fix finding; two minors (§8).

## 1. The two suite runs, the tally

Both `-v -n 2`, detached, one after the other, each with `-p r2_witness -p k5_ragged_witness` (the global RNGs seeded
by node id, the same on both sides):

| run | tree | result | time |
|---|---|---|---|
| R0 | the base's tests | **1,991 passed, 5 skipped, 1 xfailed, 92,294 subtests**; 1,997 nodes recorded, no hook error | 40:11 |
| R1 | part T's tests | **1,996 passed, 5 skipped, 1 xfailed, 92,294 subtests**; 2,002 nodes recorded, no hook error | 37:58 |

**The tally by node and subtest label** (`k3/reviewer_tools/r2_tally.py`, which compares labels, not counts):
- R0 against R1: **1,997 SAME, 5 NEW** (`TestKpAtTTSlackApply` 3, `TestKpAtTTSlackEntries` 2); no OUTCOME, FEWER,
  CASES-DIFFER, GONE, RELABELLED or MORE.
- R0 against K4's log `k4/partR_after_review_suite_v.log.gz`: 1,997 SAME. So the witnesses and their seeding change no
  outcome. Against `k4/partR_records/partR_final_suite_v.log.gz`: 1,996 SAME and one MORE
  (`test_packed_frontend::TestWhereABatchEnters::test_the_rows`, 15 to 16 subtests: R8's row, the known one-subtest
  difference).

Logs kept: `k5/reviewer_tools/r2_R0_base_suite_v.log.gz`, `r2_R1_partT_suite_v.log.gz`.

## 2. The values, node by node, on the real modes

`r2_witness.py compare R0 R1` (record `scratchpad/k5_reviewer2/out/values_R0_R1.txt`) covers **794,921 hashes in the
SAME nodes** at these sites:
- the engine;
- the 19 backend twins (`twin-in`, normalized to the real modes at the point's or frame's `N`, with the raw array
  beside it; `twin-out`, a probe-type result read as its real modes);
- `unpack_vectors`' results, compared as a set;
- `pack_batch`'s results, compared as a set;
- the uniform frontend methods, `prepare_batch`, `ut3_unscale_coordinates`, `query` and the dense reference.

The witness was validated before the handover on six hand conversions of one backend test (plan).

**Result: 1,997 nodes common; SAME 1,990, PADDING-ONLY 0, DIFFER 7; RAISED sets changed on 0 nodes.** The seven, each
read:

| node | site | why | value change? |
|---|---|---|---|
| `test_dispatch::TestDispatch::test_jit_plain_kind_two_holes` | engine-in, twin-in: 2 `traced` in A, 2 concrete in B | the sample is now packed eagerly and closed over (K3's lesson), so it is no longer a tracer inside the jit | no: the eager calls of the node are SAME |
| `test_dispatch::TestJetDtypeUnderX64::test_float32_in_float32_out` | engine-in, engine-rest, twin-in: 3 `traced` in A, 3 concrete in B | the same: `jax.jit(lambda: op(X))()` closes over `X`; the ragged line was packed inside the trace before and is packed outside it now | no: the eager numpy and jax runs are SAME; the subject (float32 out) is unchanged |
| `test_dispatch::TestDispatch::test_jit_the_sampling_functions` | unpack-out: one `traced` in A only | the probe twin's mirror unpacked inside the trace; the packed sample now gets a packed result, which the test only checks to be jax | no |
| `backend/test_optimizers::TestOracleSeam::test_point_data_reads_garbage_padding_as_nothing` | pack_batch-out: one entries hash in A only | the harness no longer packs an entries batch whose index is one array | no: engine-in and query-out are SAME |
| `test_fitting::TestExactLocalModel::test_plain_kinds_match_the_backend_exact_local_model` | pack_batch-out: two entries hashes in A only | the same (`_backend_model`) | no |
| `test_fitting::TestUniformLayerLocalModel::test_matches_backend_local_model` | pack_batch-out: one entries hash in A only | the same | no |
| `test_least_squares_oracle::TestTheEngineAdditions::test_computed_names_is_what_the_engine_runs` | pack_batch-out: three in B only | the test now packs the uniform batch itself (`pack_batch(..., 6)`, `xu`'s `N`) | no: engine-in is SAME (the engine had packed the same arrays) |

**No PADDING-ONLY:** no conversion made a garbage-padded sample clean, or the reverse.

**No RAISED set changed.** So no converted `assertRaises` is now answered by the packer the conversion put in front of
its subject. In particular `TestTheUniformEdgeOfOne`'s bare `assertRaises(ValueError)` rows raise from the same check
with the same first words.

## 3. What is left for parts S and R

`r2_left.py` reads the ragged witness's records on R1. It lists the nodes whose test code still:
- hands the uniform backend a ragged object;
- hands `pack_batch` a member already packed;
- hands `ut3_unscale_coordinates` ragged scales;
- calls a deleted name on its own line.

Results (record `out/left_R1.txt`):
- **R1: 12 nodes, all on `k5/partT_LEFT_FOR_PARTS_S_AND_R.txt`; none UNLISTED.** On R0 there were 183 such nodes,
  mostly the tool uses of `is_packed` and `pack_if_ragged` through `_derivative_data._scale` and `UniformCase`. Those
  are gone.
- **The 9 listed nodes the witness does not see** hand nothing ragged: their subject is words, an exception type, a
  behaviour, the import graph or the re-export identity. The re-export identity is static; the grep below finds it.
- `grep` of `tests/` for `pack_if_ragged`, `is_packed`, `pack_sample`, `ut3_operations.pack_vectors` /
  `unpack_vectors`, and the aliases `uo.` and `ut3o.`, finds only the subjects part R owns:
  - `test_sampling_uniform.py:327` and `:350`;
  - `test_packing.py:766-767`;
  - `backend/test_uniform_fitting.py:358`, `:364`, `:374`.

**The tool uses repointed beyond the red list are tool uses, not tests of the names:**
- `_derivative_data._scale` reads a form to choose a factorial scale;
- `UniformCase` and `garbage_padded` build fixtures;
- the `from ... import pack_vectors` lines in `test_data_metric`, `test_jets` and `test_optimizers_frontend` make
  operands;
- `test_least_squares_oracle:315` asserts that `pack_batch` packed the sample, with the same predicate;
- `test_frontend_sampling:132` builds the packed form;
- `test_curvature` and `test_uniform_curvature` make operands.

Each subject is unchanged.

**The four nodes the design classed T that part T leaves** (`TestTheUniformTwins` x2, `test_pack_batch_packs_the_
weight_by_the_rule_of_y`, `test_ragged_and_packed`): their subject is the old form (the mirror; a packed batch kept),
so leaving them for part R is right. This answers my preparation's question 1: the `'ragged'` rows are left as they
are and listed.

## 4. The AST, unit by unit

`r2_astdiff.py base T` (K4's normalization plus `pack_vectors` / `unpack_vectors` / `pack_if_ragged` / `pack_index` /
`form_of(...) == 'packed'`), record `out/astdiff_T.txt`:

**1,779 EQUAL, 15 MECHANICAL, 33 OTHER, 25 NEW, 7 GONE.**
- **No OTHER unit changed its count of assertions, subTests or literal cases, or its `assertRaises` types and regexes.**
- The OTHER units, each read on both sides:
  - local `from ... import pack_vectors` lines;
  - `pk(...)`, `su`, `zu`, `uline`, `ucp`, `pscales`, `samples[layout]` at the uniform calls, the reference unchanged;
  - `TestKpAtTTSlack`'s `'probe'` literals replaced by `self.KIND`.
- The 7 GONE are the `ut3_operations` imports; the 25 NEW are `packing` imports, the helpers `_packed`, `_unpacked` and
  `uniform_sample`, and the two new classes' bodies.

**The comparisons after conversion** (read on every OTHER unit):
- A packed probe result is read back on its real modes and compared with the same reference as before:
  - `test_sampling_typed._unpacked`: `unpack_vectors(z, SHAPE)`, and `SHAPE` is the shape `_upoint` and `_uframe` are
    built from;
  - `test_padded_start`: its existing slice by `SHAPE`;
  - nothing compares padding with anything new.
- Every pack is at the object's own `N`:
  - `frame[0].shape[-1]`, `uframe.N`, `xu.N`, `ux.N`, `self.ufr[0].shape[-1]`;
  - `max(SHAPE)`, which is the default `N` of `from_t3` in the typed files;
  - `6`, which is `xu`'s `N` in `test_least_squares_oracle`.
- Input jets are packed with `len_P = len(order)` or `len_P = 1` where `order = (2,)` or `(order,)`. `test_uniform_
  curvature` and `test_curvature` pack with `len_P = 0`, as before. Their engine-in hashes are SAME, so the packed
  arrays are the ones the engine made.

## 5. The mutants, on the identical library

`r2_mutants.py`: 14 mutants of the uniform backend at `HEAD`, K3's runner.
- **Which nodes each mutant ran on:** the nodes the witness saw reach its site, limited to the tests part T changed,
  the four `test_dispatch` units it changed, and the four harness-affected nodes that were DIFFER.
- **How the sides ran:** each side ran on its own nodes, `-n 3`. My first attempt ran the base's tests on part T's five
  new node ids; they voided as CLEAN-RED, and the rerun drops them. Record: `out/mutants_compare.txt`.

| mutant | class | base's tests | part T's | lost |
|---|---|---|---|---|
| a twin with `sum_over_samples=True` | common | 2 | 2 | 0 |
| a twin scaling its held `c` | common | 3 | 3 | 0 |
| the engine's packed `N` check dropped | common | 1 | 1 | 0 |
| the sample's `W` reversed | common | 32 | 35 | 0 (gained the 3 apply slack nodes) |
| the sample not masked on entry | common | 1 | 2 | 0 (gained 1 apply slack node) |
| the transposes' and Hessians' outputs not masked on exit | common | 1 | 2 | 0 (gained 1 apply slack node) |
| `utv`'s re-mask dropped | common | survived | survived | 0 |
| `pack_vectors` padding with 0.5 | common | 5 | 5 | 0 |
| `unpack_vectors` one width too many | common | 9 | 9 | 0 |
| the unscale scales reversed | common | 3 | 3 | 0 |
| `pack_batch`'s `N=None` one too wide | common | survived | survived | 0 |
| the engine packing a ragged jet with `len_P = 0` | removed | 4 | 3 | 1 |
| the mirror unpacking one short | removed | 2 | 1 | 1 |
| the engine's packing of a ragged `y` perturbed | removed | 2 | 1 | 1 |

**RESULT: no kill lost on a kept path.**

The three losses are on paths K5 deletes. In each, the node now packs or unpacks itself:
- `test_computed_names_is_what_the_engine_runs` packs its batch;
- `test_the_input_law_on_all_36` unpacks the probe result;
- `test_a_weight_whose_padding_would_overflow_when_squared` packs `y`.

The two survivors survive on both sides alike:
- `utv`'s re-mask is a second layer behind the engine's exit mask;
- the reached nodes pass `pack_batch` an explicit `N`.

## 6. The new slack tests

- **All five pass in R1.** My scratch check (`scratchpad/k5_reviewer2/slack.py`, on part T's tree) shows two things.
  First, in all three kinds the case's directions carry junk in the frame's padding (`D_dot` up to 3.2e3, `L_dot` up
  to 3.4e3), so the first control has something to remove.
- **The second control's body** (the `'w'` entry mask and the exit mask removed):
  - it bites for probe and apply (`Kp`'s padding about 5e8 and 8e8);
  - for entries the check still passes. The entries kind has no `'w'` input (its sample is the index, which has no
    edge), so the control has nothing to remove.
- **Leaving it out of `TestKpAtTTSlackEntries` is right,** and the class docstring says why.
- Each control asserts `the padding is not zero` by regex, so it cannot pass on a real-block failure.
- The mutants confirm the apply controls bite: the exit-mask mutant and the entry-mask mutant are each killed by the
  new apply control they target (§5).

## 7. Outside the suite

- **`test_jax_absent.py`'s subprocess script, read by hand:**
  - `packing` is imported in that script (line 155) and `ux` is built there;
  - `prep.ut3_unscale_coordinates(ux.data, packing.pack_vectors(scales, N=ux.N))` keeps the line's subject (numpy in,
    numpy out, with jax absent). The node passes in R1.
- **The implementer's other evidence, cross-checked from their records:**
  - `k5/partT_proto_red.txt` (the prototype library with these tests) has 22 red nodes. They are the 21 of the left
    list plus `test_data_preparation::...::test_equal_to_ragged_...` (part S's `assertIs`). `comm` of the two lists
    shows nothing else.
  - Their tally (`k5/partT_tally_base_vs_T.txt`) agrees with mine.
  - I did not rerun the slow tier or the floor (`k5/partT_slow_and_floor.txt`: 52 passed and 13,076 subtests; 26 files
    passing). The changed files are covered by my R1 run on the current environment.

## 8. Minor findings (no action required for the sign-off)

1. **minor: values that moved out of a trace.** In three `test_dispatch` nodes the packing moved out of the jit (K3's
   lesson), so the witness sees concrete hashes where it saw `traced`. Their values inside the trace cannot be compared
   by hash. The eager twins of the same calls are SAME, and the tests' subject (jax out, float32 out) is unchanged.
   Recorded here so that part S's reviewer reads these three nodes the same way.
2. **minor: a test disabled by attribute.** `TestKpAtTTSlackEntries` drops its inherited test by setting it to
   `None`. Both unittest and pytest skip a non-callable, so two nodes are collected, and the docstring says why. A
   reader of the probe class could miss that a subclass removes one of its tests; a one-line comment on the probe's
   second control, naming the entries subclass, would help. Optional.

## 9. What I ran, and what is left running

- R0 and R1, as in §1.
- `r2_tally.py` three times, `r2_witness.py compare`, `r2_left.py` on R0 and R1.
- `r2_astdiff.py`; the `grep`s of §3; the slack script; the mutants twice (the first run's base side voided as
  CLEAN-RED, as said in §5).

Records: `scratchpad/k5_reviewer2/` (`runs/R0.gw*`, `R1.gw*`, `K0.*`, `K1.*`; `out/`; `mut/`). R1's witness records
are the reference for part S's values. Nothing is running.
