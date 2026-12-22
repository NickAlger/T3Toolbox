# K6, the build reviewer's plan (parts A, T, R)

Written 2026-12-04 by the reviewer of K6's build (Claude), before part A's handover, on `k6-wip` at `984732a4` (library
= K5's `9bf45937`). Against: `K6_DESIGN_NOTE.md` rev 1, `k6/prose_edits.md`, `K6_DESIGN_REVIEW_r2.md` §3. Scratch:
`scratchpad/k6_build_reviewer/` (`base/` = `git archive HEAD`; `protoA/` = the designer's `proto_edit.py A` on it;
`out/` records). `S`, `RT` below: that scratch folder and `k6/reviewer_tools/`. Python: the `t3toolbox` env, `-B`.

## My tools (`k6/reviewer_tools/b_*`; each checked on `base/` and `protoA/` before the build)

| tool | what | checked |
|---|---|---|
| `b_snap.sh OUT` | freeze the working tree's `t3toolbox tests docs examples pyproject.toml` (tracked + untracked, minus the other sessions' `docs/howdoi`, `examples/howdoi`) | a snapshot of today = `base/`, byte for byte |
| `b_witness.py` (pytest plugin `-p b_witness`, `B6W=prefix`; `compare A B`, `names P`) | per node, every OUTERMOST call of a K6 function by its old or new name, normalized to `(operation, kind, order, inputs hash) -> result hash / RAISE type` (+ which result leaves ARE inputs) | hand conversions of 5 tests: right ones SAME-VALUES; a wrong-kind dict inside an `assertRaises`, and to_taylor for to_derivatives in a vacuous assert, DIFFER; two runs of `test_jets`+`test_data_preparation` at `-n 2` identical; the wrapping changes no outcome |
| `b_extra.py [--x64]` | bar (2) beyond the battery: `W = (0,)`, `(3, 0)`; orders `(0,)`, `(0, 0)`, `(1, 0, 2)`; `d = 1` of size 1; float16, complex128, int32; mixed precisions; six forms of `length`; jax f32 eager and `jit` (frontend included), x64; the docstrings' result shapes | `protoA`: 3,688 cases, 0 differ, 0 both-raise, f32 and x64; a mutant (`probe_derivatives_to_taylor` multiplying): 48 differ |
| `b_records.py old BASE NEW` / `member` | the rows `k6_today compare` skips: every non-`.new` row's verdict and whole words, every array bitwise; the member's 196 arrays | base vs protoA: 360 rows, 644 arrays, 0 differ |
| `b_mutants.py list / run TREE OUT [ID]` | 29 mutants, one per new function and per refusal family (J2, J3, J4 container and words, J5, J8, J10, S2 count and words, F1, F2), dtype (B05), dispatch (B13), `y` returned itself (B22); baseline-red nodes excluded from killers | every replacement occurs once in `protoA`; on `protoA` (no new tests) B01 survives as it must |

Inherited, re-run on my copies: `k6_today.py` (base = the design reviewer's record exactly; base vs protoA 359
bitwise, 0 differ; the old rows identical), `k6_member.py` (196 arrays = its record), `member_arity.py` (today's: the
two-element member raises numpy's unpack error in both calls, five elements one, the rest pass; a list of four passes), `battery.py inprocess` (protoA: 5,620 / 0 differ), `refusals.py` (protoA: 94 of
149 pass, the J rows, six of the seven S2 rows, F1/F2, the unchanged D1/C4; the other 55 are R's), K5's `r4_static.py`
(surface + import graph + `typ.Any`; base vs protoA: exactly the 7 + 4 + 11 names, `data_preparation -> contractions`,
four `typ.Any`s on the private readers' `value`), K3's `r2_tally.py`. Note: `k6_today compare` loads an old object
array only when its new row runs (they raise by design): sound, but `b_records` is the full check.

## Part A: at the handover

1. `b_snap.sh $S/A`; **start the long run at once**: the whole suite on `$S/A`, `-n 2 -v -p b_witness`
   (`B6W=$S/runs/A`, `PYTHONPATH=$S/A:$RT`), log gzipped, detached, waited on by PID. It is part A's tally AND part T's
   "before" for the witness.
2. Meanwhile, light and one at a time (`free` watched): `r4_static.py base A`; `k6_today record` + `compare` +
   `b_records old`; `battery.py inprocess`, and `save` on base / `compare` on A; `b_extra.py` and `--x64`;
   `refusals.py` (the same 94 rows pass as on protoA); the three modules' doctests.
3. Read: the diff (`git diff`), the new functions against prose §2 (code, words, docstrings, the signature columns,
   comments), the new tests (each oracle independent of the code: factorials written out, `np.linalg.norm`, dense
   tensors; no test that compares the code with a copy of itself), the handover.
4. After the suite: `r2_tally.py k5/partR_final_suite_v.log.gz A.log` (the base: same library): only NEW nodes, the
   two pinned-list nodes changed, nothing GONE/FEWER. Then the mutants, serially: mine (`b_mutants.py run $S/A`) and
   the designer's A set (M1-M7, M12, M15, M16, M18, M19), each killed by a named test.

**Bars.** (1) nothing that ran before changes: the tally; `b_records old` 0 differ; (2) every new function bitwise
and dtype-equal: battery 5,620 + `b_extra` both modes, 0 differ; (3) every refusal of A the table's, fix run to its
end; (4) the new tests can fail (mutants); (5) texts true (doctests, shapes), signatures in style, surface and import
graph exactly prose §2 / note §7.3 for A.

## Part T (where the risk is expected)

1. `b_snap.sh $S/T`; start the same suite run with the witness (`B6W=$S/runs/T`).
2. `r2_tally.py A.log T.log`: every node SAME (the same labels), nothing NEW/GONE. `b_witness.py compare runs/A
   runs/T`: every node SAME or SAME-VALUES; DIFFER, ONLY-A/B, REORDERED each explained or a finding.
3. `diff -r $S/A/t3toolbox $S/T/t3toolbox` empty (T changes no library line).
4. The 34 variable-kind test sites (`grep NONLITERAL k6/sites_533168b7.txt | grep tests/`) read by hand on T, and
   `test_jax_absent`'s two subprocess scripts (the witness cannot see a subprocess).
5. `k6_sites.py $S/T` / `k6_scan.py`: no old name in examples or pages; in tests only inside the nodes of note §5.2's R
   table (they keep today's call form until R). In particular a kind loop that includes `'entries'` for the converters
   (`test_jets`' `CASES`) must not be converted to an identity lambda (a vacuous subtest): it stays old until R.
6. The six examples on A and on T, serially after the suite: the same lines but the seconds; the two pages' doctests.

## Part R (the list, for now)

`refusals.py` 149/149 (whole words, every fix to its end, n1's "a tuple of four"); `k6_member.py` (the first three
elements bitwise today's; its call-site rows need the new `geom` argument) and `member_arity.py` (2, 3, 5 and a list
of 4 refused in S1's words through `padded_start` and `newton_cg(padded_from=)`; a member without `timing`: Python's
`TypeError`); `k6_today compare` base vs R (359 bitwise) and `b_records` (the not-renamed rows: only the table's
changes); `battery.py compare` against the base; the witness T vs R (values the same; only raises change, each a table
row); the tally T vs R against note §5.2's R table (the compat run's 21 red nodes); n1, n2; `k6_sites` finds no
reference to a deleted name; `r4_static` (the end surface, `inspect` gone from `optimizers`); `dead_copies.py`; mutants
M8-M11, M13, M14, M17, M20, M21; the gate at `-n 2`, the slow tier serially, the floor (`tttt`) on the changed files.

## Questions on the design, read fresh

- **T's "no old name left in tests" cannot hold at T** (note §7.2 says only "the same nodes and labels"; the brief's
  T bar says no old name): the R-table nodes keep today's call form until R. The check is "old names only in those
  nodes"; at R, none.
- **The entries kind in the converters' kind loops** has no successor: at T such a subtest must keep the old call (or
  the node is R's); an identity stand-in would keep the label and test nothing. To check by hand at T.
- Minor, as today: the frontend's faces read `np.shape(w)[-1]` of every sample member before any member is checked,
  so a number in the sample is a raw `IndexError` (measured on protoA and today, both faces; the design lists "a member of a sample that is a number" as not
  refused). Not a K6 regression; worth one line in the handover's out-of-scope list at most.
