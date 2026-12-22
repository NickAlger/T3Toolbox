# K3, third reviewer: plan for part A's build review

Third reviewer of K3 (Claude), 2026-12-01. Written after round 1 of the texts' review
(`K3_partA_TEXTS_REVIEW_r1.md`, NOT YET).

Scratch is `scratchpad/k3_reviewer3/`:

- `base/`: `git archive c6be9169`, which is `569baaa6`'s library;
- `proto/`: base with `proto_edit.py`, `proto_edit_r1.py` and `protoA.py`;
- `proto_p1/`: proto with A7 and A8, and part T's tests as of 20:30;
- `v265/`: `git archive v2026.5.0`;
- `attack_proto.txt`: the prototype's output of `r3_attack.py`, kept to compare with the build's.

Rebuild any of these with `git archive` if they are cleared.

## 0. Before the build: the texts' round 2

Check the response to S1 to S7, then rerun `r3_texts.py` and `partA_rundocs.py` on the revised prose.

## 1. The build review, in order: the long runs first, detached, one at a time

The machine has 13 GB. Ask the orchestrator whose turn it is, and never run beside part T's runs.

1. **R2, the suite `-v`** on part A's tree. Run it with reviewer 2's witness plugin (`r2_witness.py`,
   `K3W_VALUES=1`), detached, `-n 2`, about 40 minutes. It anchors the tally against part T's `-v` log and the value
   comparison of every node whose test is unchanged between T and A.
2. **The gate**: `run_gate.sh --detach -n 2`, then `wait`. It covers the doctests, the quickstart, every page, the
   examples and Sphinx `-W`.
3. **The slow tier, serially and alone.** K3 reaches the translation and the entries fits.
4. **The floor (`tttt`), serially**, on the new and changed test files and the touched modules' doctests. Note that
   numpy 1.22 reads an uneven nested list as an object array, so R3's case gets R1's words there; CI's floor
   (numpy 1.26) gives R3's.

## 2. While the long runs go: the static and quick checks

| check | tool | the bar |
|---|---|---|
| every text of prose §5 is in the tree, word for word; every replaced 'before' text is gone | `r3_texts.py TREE -v` (mine; on base the 'before' blocks are FOUND and the 'after' blocks ABSENT, validated) | every 'after' block FOUND; read each 'before' block that is still FOUND |
| every row of §0: type and exact words | `r2_partA.py --jax` (reviewer 2's) | every check ok, apart from the tool's K2-through-the-batch expectation (§1 of my review) |
| the attack: the docstrings' claims, containers, members, the order of faults | `r3_attack.py` (mine), diffed against `attack_proto.txt` | each difference is a placeholder of protoA replaced by §0's words, or a finding |
| refusals and acceptances against the dense truth | `k3_refusals.py --mode k3 --jax`, `k3_dense_index.py --api new --jax` | every row PASS |
| the values of every entries entry point | `k3_values_witness.py --form new` against `records_569baaa6/values_witness_old_form.json` | 0 differences |
| §3.12 | `r2_released.py` on the build against `base` and `v265`; `released_rows_A.py` | the rows of the note; the README line (S1) changed |
| the public surface | `r2_surface.py --diff` | exactly the note's §7.2 list; `_as_index` kept |
| the scans | `k3_scan.py`, `k3/k3_sites.py`, §5.15's grep, plus my wider grep: `\(d,\) ?\+ ?W\|entries\(np\.\|one row per mode` over `t3toolbox/`, `docs/`, `examples/`, `README.md` | no OLD site outside `packing` and the uniform frontend; no array index on the ragged layer; no prose naming a deleted function |
| the signatures | each changed line of the diff at 120 columns or fewer; within each signature, names and types aligned, comment columns aligned per group, continuation lines under their comment (`k0/reviewer2_tools/unitdiff.py`, then by eye) | S3 resolved as written in the prose |
| the docs as built | the Sphinx HTML pages of `x.entries`, `t3_entries`, `dense_entries`, `index_to_one_hot`, `LeastSquaresBatch.take`, `pack_batch` | the doctests render; every `:py:` role links (a relative role to a moved name resolves to nothing and `-W` stays silent) |

## 3. What the inherited tools do not cover (my additions)

- **S2, R3's words on the backend paths.** `r3_attack.py`'s 'uneven nested' row, through `t3_entries`,
  `dense_entries`, `sdef.z` and `tv_entries`.
- **S4, a bool packed index in a uniform entries fit.** I will add the check to `r3_attack.py` once it is ruled.
  Today the check is the snippet in my review: `prepare_batch` with a bool `(d,)+W` index, then the oracle's
  `query`.
- **M10, E5 through the frontend.** `x.probe_corewise_transpose(ww, packed_c)`, `T3Tangent.probe_transpose` and
  `probe_corewise_hessian`.
- **The 18 faces' See Also** (if S6 is ruled yes): each names `'u' + face`.
- **P1's five subtests** listed as EXPECT in the handover with their new type: the list is in §3 of my review.

## 4. Mutations (a scratch copy, `python -B`), each with the test that must kill it

These are on top of the note's §5.3 and the plan's §4:

- the conversion before the reader again (S2), killed by an R3 row through `t3_entries`;
- `_uniform_index` without the dtype check (if S4 is ruled that way), killed by the bool packed-batch row;
- the reference's member statement reading `dtype.kind in 'iub'` (bool admitted), killed by the reference's bool row;
- A4's count check moved after the reader, killed by the empty-index row of `index_to_one_hot` (an `IndexError`, not
  the `ValueError`);
- `take` returning a list for a list index, killed by the readers' test that a drawn index is a tuple (D3).
