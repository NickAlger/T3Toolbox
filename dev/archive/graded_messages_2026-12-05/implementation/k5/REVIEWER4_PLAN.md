# K5 part R: the fourth reviewer's plan (Claude, 2026-12-04)

Part R's build review, the last of K5. Scratch: `scratchpad/k5_reviewer4/` (`Sx/` = `git archive 8f420e40`, part S's
commit, identical to the working tree at 04:30 CT; `R/` = `BASE=8f420e40 remake.sh R1 R2 R3 R4 R5_tests R6 R7
R8_item5`; `Spkg/t3toolbox_T` = `Sx`'s library frozen by `r3_mkT.sh`; `Rmut/` the mutants' copy; `out/` records;
`runs/` the long runs). Every run `python -B`, the t3toolbox env, `PYTHONPATH=<tree>:k5/reviewer_tools`.
**Reference for "nothing moved":** `scratchpad/k5_reviewer3/runs/R2.gw*` and `R2_v.log.gz` (part S's suite with
`r2_witness` and `k5_ragged_witness`: 2,006 passed, 95,078 subtests).

## When the handover comes: the order (one heavy run at a time, detached, waited on by PID or file)

1. **At once, before reading:** remake `R2/` from the handover's base and steps, `diff -r` against the working tree's
   `t3toolbox/ tests/ docs/ examples/`; then **R3: the suite `-v -n 2 -p r2_witness -p k5_ragged_witness`** on the
   working tree's copy (`R4W=runs/R3`, `K5W=runs/K3`), as R2 was run (about 40 min).
2. **D3: the dual-engine witness** (`r3_dual.py`, `R3D=runs/D3`, `R3D_T=Spkg`) on reviewer 3's 40 files (its
   `runD2.sh` list), `-n 2`, after R3 (two libraries per worker beside the suite's peak is too tight).
3. The gate without its suite (`run_gate.sh --detach ... doctest-modules doctest-quickstart doctest-pages examples
   sphinx`) on the working tree; then read the three rendered pages (`uniform_equivalence_contract`, `naming_conventions`,
   `glossary`) and the twins' and engine's rendered API pages for the roles part R writes (`nitpicky` is off).
4. The slow tier, serially: `test_sampling_uniform.py`, `test_oracle_sweep.py`, `backend/test_uniform_curvature.py`.
5. The floor (`tttt`): the 13 changed test files and `test_dispatch.py`'s program-size and gradient classes.
6. Mutants: the builder's `k5/mutants_R.py` (53, on a copy of `R2/`), mine `r4_mutants.py` (55), and K5r2's
   `r2_mutants.py` and K5r3's `r3_mutants.py` (no kill lost on a kept path).
7. While they run: the static checks (`r4_static.py`, `k5_scan.py`, the text scan) and the diff read as code.

## The bars of part R, each with its check

| bar | check | tool | pass |
|---|---|---|---|
| (1) no value moved | tally by node and label, R2 log vs R3 log | `k3/.../r2_tally.py` | SAME, but: part T's 21 left nodes converted or replaced (none GONE without its replacement), the new R nodes, the deleted-with-subject nodes (§5.2), each explained |
| | values on the real modes, node by node | `r2_witness.py compare R2 R3` | SAME; a DIFFER only where D3 shows the call now refused (a test's subject) |
| | every engine and unscale call, R replayed on S | `r3_dual.py report runs/D3` | no DIFF / RND / SZ / ZEROED: every call that runs on both is BIT; S-RAISE-ONLY rows = the table's refusals only; RAISE-DIFF only the table's changed words (E6, E7, E11, E14, D5's rule words on both layouts) |
| | 550 arrays, 1,857 junk rows | `k5_values.py`, `k5_junk_matrix.py` | bitwise part S's; every block clean (the cast's four `'w'` rows apart) |
| (2) every refusal is the table's | 150 rows: whole message, the named fix run against ragged, each engine and twin row again under `jax.jit` | `r4_table.py` | ALL ROWS AS WRITTEN (on `R/` now: 150 / 150; on part S 19 / 150, the ACCEPT rows) |
| | the 65 rows of K5r1 | `k5_refusals.py` | 65 / 65 |
| | the builder's class | `TestTheUniformBackend` read: each row's words before `;` exact, the fix asserted, the fix run | as the table |
| (3) nothing the design keeps is refused | the frontend end to end | the suite (R3); `test_packed_frontend`, `test_frontend_sampling` | green |
| | a backend user's walk on raw arrays | `r4_walk.py`: per kind the oracle on the point and the frame, `newton_cg` and `mc_sgd`, against ragged, helpers `frame_shape`, `frame_stack_shape`, `frame_padded_width`, the checkers, the packers, `pack_batch` | WALK CLEAN (on `R/` now) |
| | the ragged layer | D3: ragged calls BIT; `r3_verdicts.py` both trees | only D5's rule words change |
| (4) the deletions complete and announced | the names nowhere | `k5_scan.py` A; grep of docs, examples, README | none but the absence tests |
| | a 2026.5.0 caller | `k5_released.py` diff part S vs R | B1, B3, B4, R1-R7, R10, R22, R24 change, each to the table's refusal or `AttributeError`; the list for P19 |
| (5) silent answers | the released one closed | R24 / B3 / B4 | refused |
| | the open one stated | read: engine, `ut3_sampling`, `utv_sampling` module texts | the precondition in each |
| (6) surface, imports, `typ.Any` | `r4_static.py Sx R` | | + `frame_padded_width`; - the four of `ut3_operations`, `pack_sample`; imports - `ut3_operations` x7, + `packing` x2, no cycle; `typ.Any` - 27 + 7, each of the 7 a refuser's |

## My mutants (`r4_mutants.py`, 55; tier 1 the named file, tier 2 17 files if it survives)

B (21): each twin converting one ragged per-mode argument itself (the mirror back on one argument): must meet a test.
C (8): a refusal reading the wrong argument (E4 reads `y`; E5 reads the sample; E8/E9 the first supercore only; E10
the sample; O1 `y` only; O2 not for entries; B1 the first member only; E1 skipped when `y` is given). D (14): one
row's words after `;` or a fix's `N` (E1 `N+1`, `len_P` dropped; E3/E4 both `y`; E5's `c`; S2 `N=d`; O1 `N-1`; a twin
naming the wrong twin; E7's endings swapped; E8's `H` label; S5's part; B1's word; F1's; the end helper; E2's packer).
E (3): `frame_padded_width` off the second store, the rank axis, the store before the shape. F (5):
`ut3_unscale_coordinates` loosened by one axis (scales' `N` or `d`; the TT supercore's `d`; a mask's last or first
axis). G (3): a deleted name restored. H / Hc: the twins-with-junk test made self-referential, with `ut3_probe`
doubling its result: H must SURVIVE and its control Hc (the real test) be KILLED (`_masked` as a product is no good
for this pair: its `nan` fails the self-referential test too). 56 in all.

**Validated on `Rmut/` (part R's steps):** D1, D10 to D14 KILLED at tier 1; H SURVIVED and Hc KILLED (the test's
ragged reference is what kills). **B `ut3_probe_corewise_hessian` converting a ragged `c` SURVIVED both tiers** (381
nodes of 17 files): no test pins E5 through the probe Hessian (the held `r`); `r4_table.py`'s row shows the library
right. The other 50 wait for the handover.

## Measured while preparing (copies; nothing heavy; the full mutant run waits for the handover)

- `k5_refusals.py`: S 11 / 65, R 65 / 65. `k5_values.py`: R bitwise S (550). Junk matrix on R: every block clean but
  the cast's four `'w'` rows (as on S). Released rows S vs R: B1, B3, B4, R1-R7, R10, R22, R24 changed as designed;
  **R25** (a 2026.5.0 transpose call, `c` first) goes from `pack_vectors`' `TypeError` to `frame_form`'s `ValueError`
  (the twin's layer check reads `c` as the point), as R20 already does: for P19's note.
- `r4_table.py`: R 150 / 150 (jit included); S 19 / 150. `r4_walk.py`: R CLEAN (oracle to 2e-16, optimizers to 8e-14).
- `r4_static.py`: exactly the designed surface, imports and `typ.Any` (27 / 7).
- `r3_dual.py` on two files (R vs S): every call BIT or a raise; RAISE-DIFF on the ragged layer too (D5's words).

**My copies predate the first read** (`K5_partR_PREREAD.md`, finding 1: a uniform frame's store given as a tuple):
if its closer changes a step, `r4_table.py` and `r4_mutants.py` (`list` mode checks every anchor) are rerun on the
remade tree first, and a store row is added to the table from the closer's words.

## Questions found while preparing (to confirm on the built tree)

1. **`TestTheTwinsWithJunk`'s docstring is wrong about `ut3_full_sum`** ("not the engine's and masks by a product
   ... checked on the clean point"): it is one engine call, and `inf` / `nan` in its point's padding (rank and mode)
   give the clean sum (measured). The row could take the hostile point; the sentence is false.
2. **E7's second ending names "an apply or entries c"** for every held variable without a mode axis, a probe kind's
   held `f`, `r_block_sumsq`, `Jp_norm_sq` included (the table's words, signed off; minor).
3. **Prose §0 "Unchanged, measured"** says the ragged layer's refusals do not change, but D5 moves the engine's `y` and
   full-weight words on both layouts (the dual run shows ragged RAISE-DIFF): the record should say which.
