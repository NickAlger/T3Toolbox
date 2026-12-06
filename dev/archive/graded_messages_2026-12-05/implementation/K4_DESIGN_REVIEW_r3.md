SIGN OFF

# K4 design review, round 3

Second reviewer (Claude), 2026-12-02 night. Reviewed: `K4_DESIGN_RESPONSE_r2.md`, the note and the prose at revision 4
where they answer round 2, and the prototype rebuilt from `git archive HEAD` plus all five scripts (`proto_edit.py`,
`_r1`, `_r2`, `_r3`, `_r4`), then `prose4_apply.py --proto` (scratch `scratchpad/k4_reviewer2/p4/`).

**Verdict: SIGN OFF.** S1, S2 and M1 to M5 are resolved as written, and the changes break nothing I can find. There is
no new finding.

## 1. What I ran on the rebuilt prototype

| check | result |
|---|---|
| `r2_old_pins.py` against `r2_pins_v265.npz` (2026.5.0) | as in round 2: every row that ran in 2026.5.0 gives its tensor (< 1e-10); the only differences are the three adam-on-manifold rows (decision 123, not pinned) and the entries tuple index, which 2026.5.0 refused and K3 accepts; **the ragged start given a packed sample now raises T2** (`TypeError: newton_cg: the old call form takes a ragged sample on a TuckerTensorTrain, ...`) |
| `pytest --doctest-modules t3toolbox`, §4 pasted | 338 passed |
| the drafted doctests | `doc_batch`, `doc_batch_unpack`, `doc_uniform_entries` pass. `doc_packed_vectors.txt` (revision 0's draft, 08:15) fails 2 examples only because its closing `"""` sits on the expected-output line, an artifact of the draft file. The class docstring itself passes in the module run |
| pages `uniform_equivalence_contract.md`, `glossary.md`, `sharing.md` | pass |
| `r2_fresh.py` | as before: every property row ok; the one FAIL is the per-leaf `in_axes`, which the docstring says is refused. B7n now answers `pack()` and `unpack()` on a batch with no per-mode member, with a `ValueError` in its words |

## 2. Round 2's findings

- **S1: resolved.** A probe batch of `y` only, and one of a full weight only, pack at `N=None` (`N = 6`, the largest
  width) and at `N=9`. Each round-trips to the given arrays exactly.
- **S2: resolved, as ruled.**
  - `allclose` returns a numpy boolean of shape `()` and runs under `jax.jit` (`True`).
  - Junk (1e3) in one object's padding leaves it `True`.
  - Other mode sizes raise P9's `ValueError`.
  - The test's oracle is the norm test, written out.
  - The `corewise_equal` precedent holds: `UniformTuckerTensorTrain.corewise_equal` returns a Python `bool`, so a
    Python `bool` here is consistent. `corewise_equal` is `False` for different padding, `True` for itself, and
    `False` for a ragged tuple, without raising.
- **M1: resolved.** One interim sentence per kind of method, each consistent with what part A's tree is designed to do.
  The entries methods are unchanged in part A. Part A's review checks each sentence against the built tree.
- **M2, M3, M4 (T2), M5: resolved** in the texts (prose §3 for `pack` and `unpack`, §0 T2; note §5.2's rule for the
  `assertRaises(ValueError)` sites; §5.1 item 9's line on adam).

## 3. What part A's build review must check first (round 2's §6, unchanged)

1. Part A's `-v` run on A's tree, against the base node by node. This is the red list, and every red node must be of
   the export-switch class.
2. The batch: the round-trip laws, B7, B7u, B7n, S1's two batches, and `allclose` (0-d, under `jit`, junk in the
   padding).
3. The interim docstrings (M1), each true of A's tree, with no "mirror" sentence stated as permanent.
4. `PackedVectors` under jax (`r2_fresh.py` §A, §B), and `k4_frontend_check.py --mode k4` on A's accepting methods.
5. Nothing of part R in A: today's forms still run. `k4_released_rows.py` on A's tree should show 0 changes against
   the base.

Nothing is left running.
