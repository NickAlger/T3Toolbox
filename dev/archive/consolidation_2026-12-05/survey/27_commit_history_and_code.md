# Survey 27: the commit history of the refactor, and the code as it stands

Sources: `git log` / `git show` / `git diff` on `graded-messages` against `v2026.5.0` (= commit `4463231f`; the tag
object is `116bd741`), the side branches, and the code under `t3toolbox/`. Where a fact needed a document, the
implementation log `dev/graded_messages/implementation/LOG.md` (cited as LOG with line numbers) or the decision log
`dev/graded_messages/implementation/K_ARC_DECISIONS.md` (cited as KD with the entry number) was read briefly.

**The branch moved during this survey.** At its start `main..graded-messages` held 364 commits, ending at `ae7db51d`
(2026-12-05 22:52). At 23:13 two merge commits were added: `2200e159` (merge of `validator-plan`) and `8530f679`
(merge of `howdoi-docs`), so the branch now holds 372. In the same window the local side branches were deleted (see
section 5, item 1). Everything below about "the refactor" is measured at `ae7db51d`; the two merges are reported
separately. `main` (`c96b19db`) is three `dev:` commits past the tag (the working folder moved in, 11-15 17:55 and
18:05) and has not moved since.

Vocabulary used below:
- **slice**: one planned, reviewed unit of work, landing as one commit on `graded-messages` (P = Part 1, the
  graded-messages refactor of the sampling layer; M = the data-metric arc; K = the packing arc).
- **side branch, squashed**: a slice built in several reviewed parts on its own branch, then landed on
  `graded-messages` as one commit.
- **gate**: the per-slice check script `dev/graded_messages/implementation/run_gate.sh` (made in P0): the suite,
  module doctests, the quickstart, the doc pages, the examples, Sphinx with `-W`, the slow tier.
- **floor leg**: the CI job on the oldest supported stack (py3.9, numpy 1.26, jax 0.4.30); the **current leg** is
  py3.11 / numpy 2 / jax.
- **kind**: one of the three sampling operations, `'probe'`, `'apply'`, `'entries'`. **jet**: Taylor coefficients of
  a sampling output in one or more jet variables; the **jet shape** `order` is a tuple of highest orders.
- **engine**: `backend/sampling_variables.sampling_variables`, which computes every sampling variable from one
  declared graph. **oracle**: the fitting layer's extension point (`LeastSquaresOracle`), queried by the optimizers;
  **batch**: its data (`LeastSquaresBatch`).
- **ragged / packed**: a per-mode object as a tuple of `d` arrays (ragged layer) or as one zero-padded array with the
  mode axis first (uniform layer). **junk**: arbitrary (possibly non-finite) values in padded slots.
- **old call form**: the 2026.5.0 optimizer signature with a kind string (`newton_cg(geometry, 'apply', ww, b, x0)`),
  translated into the new form by `_translates` in `t3toolbox/optimizers.py` since P16, to be deleted in P17.

---

## 1. Timeline by day

Commits per day on `graded-messages` up to `ae7db51d` (364 in all): 11-15: 18, 11-16: 91, 11-17: 34, 11-19: 9,
11-20: 19, 11-21: 26, 11-22: 27, 11-23: 18, 11-24: 1, 11-25: 7, 11-26: 1, 12-01: 18, 12-02: 20, 12-03: 10,
12-04: 15, 12-05: 50. No commits on 11-18 or 11-27 to 11-30 (K1 was being built on `k1-wip`, 11-26 00:10 to
01:36 and from 11-30 23:49). Co-author trailers: Claude Fable 5.2 on 265 commits (11-15 to 11-19, 11-25 to 12-05),
Claude Opus 5.5 on 99 (11-19 to 11-24). All 364 are authored `NickAlger`.

**2026-11-15 (Sat; 18:33 to 23:35).** Design phase begins on the branch, right after the release (`main`'s last
commits 16:42 to 18:05). Decisions recorded as "Target decisions" rows: 6.7 (rescalings are library functions), 2.3
(the derivative-mode adapter), 2.9 (a term carried over the orders by a scan through `xscan`, after three forms were
compared), what "public" means for a sampling variable (every variable public), zeta, the type catalog (sections 13,
14), the notation "four letters and a basis", and a table of variable diagrams.

**2026-11-16 (91 commits).** The notation change closed after two editor/reviewer rounds (`78b40161` to
`0d23d99c`). Target decisions 3.3, 3.6, 3.7, 4.1 to 4.5, 3.4, 6.2 to 6.5, 8.1 to 8.4 (the oracle is named, 8.2,
`726a755b`), 9.2, 9.3, 9.7, 5.2, 5.4 to 5.6 (log entries 60 to 95). A pause 04:54 to 13:52. 16:46: the refactor
split into Part 1 (what is computed) and Part 2 (how it is carried out), entry 94. 17:14 to 18:04: the Part 1 plan
drafted (r1) and reviewed in four rounds to "agree". 17:14 and 17:18: the branch's commits re-authored to NickAlger
(section 5, item 3). 18:14 to 21:03: names (N16: "object, sample, what is applied"), open points O-1 to O-26
answered (entries 96 to 109). **21:18: the Part 1 plan approved** (`ad8c1c79`, entry 110). 23:36: **P0** (`8b57bc1f`),
the baseline: gate script, inventory, 1,407 passed, 5 skipped, 49,058 subtests on the unchanged tree.

**2026-11-17 (34).** Entries 111 to 114 (the contraction order inside a step carried to Part 2; the site group `S`
removed; the affine group `A` kept; jets in several variables noted as future). **P1** 03:24, **P2** 09:57,
**P3** 12:51. 12:59: a planned pause after P4. 13:50 to 14:45: "one jet group of any number of axes" decided in
principle (entries 116 to 120; `entries` is order 0 only; jet letter `J`). **P4** 15:14. 15:34 to 16:04: the
jet-group plan change (slices P4a to P4d) drafted, three critic rounds, agreed; 16:30 the plan with P4a to P4d,
awaiting the maintainer. Pause.

**2026-11-19 (9).** 10:18: the work moves to the maintainer's laptop. 11:46: the plan signed off, laptop baseline.
**P4a** 14:08, **P4b** 15:39 (fixes a floor-leg hang: jax 0.4.30's default `'optimal'` einsum path search on the
dense reference module), CI fixes to `subTest` labels 15:59 and 17:42, **P4c** 17:17, **P4d** 19:18. The jet
sub-arc complete; first planned pause (19:43).

**2026-11-20 (19).** 00:25: the maintainer's pause answers; a test guard that every `subTest` label is a builtin
(`tests/conftest.py`, approved at the pause); P5's design. The engine sub-arc in one night: **P5** 02:57, **P6**
04:07, **P7** 05:12, **P8** 06:33, **P9a** 07:59, **P9b** 09:21. Paused by the maintainer mid-P10 (11:31 to 14:10).
**P10** 14:15, **P11** 17:13 ("the additive phase closes"); second planned pause. Evening: the plan updated for the
corewise surface; O-48 decided; P12 designed and split. **P12a** 22:49.

**2026-11-21 (26).** **P12b** 00:21, **P13a** 01:56, **P13b** 03:30 (24 frontend `*_derivatives*` methods removed;
`docs/chunking.md` deleted), **P14** 06:41 (the oracle and its batch), **P15** 08:37. Third planned pause: `keep=`
replaced by `computed_names`, `frame_shape` added (11:37 to 12:22); 13:14 the Part 1 slowdown measured, benchmark
scripts for Part 2. **P14b** 13:36. P16 built in four parts on `p16-wip` (13:37 to 23:05), squashed as **P16**
`eb4d5732` 23:05 (the fitting layer on the oracle). 23:16 the sampling audit; 23:48 first draft of the data-metric
sub-arc; 23:56 CI test fix for P16 (`25fdfed1`).

**2026-11-22 (27).** The data-metric plan refined and signed off by its reviewer (00:08); lightweight typing folded
in as its section 9 (01:53 to 02:05). 11:36 notation decided (jet groups `P`/`Q`, `M` the data metric, `[G]`
presence). 12:04 to 12:55 the maintainer's answers to its questions Q1 to Q12; plan complete. **M0** 15:50 (rename
`J` -> `P`), **M1** 17:24. 17:57 the M-arc decision log. M2 built on `m2-wip` from 18:08.

**2026-11-23 (18).** **M2** 00:34 (from `m2-wip`); M2's floor-leg CI failure investigated; **M3** 03:05 with a CI
test fix (`66bdbc1c`); **M4** 04:25; **M5** 05:57. 06:27 "CI green on the whole M arc". Stop for the maintainer.

**2026-11-24 (1).** 14:46 `3375d213`: the packing investigation and its decisions (`PACKING_REFACTOR.md`,
`PACKING_INVESTIGATION.md`, audit plugins), principles G1 to G3; carries the one direct library edit (section 5).

**2026-11-25 (7).** 16:20 the packing sub-arc planned (K0 to K7), reviewed, signed off (`1eda7fc8`). 16:22 a new
orchestrator handoff. 18:13 K0 designed (three review rounds). **K0** 20:46 (the old kernels deleted). 21:14 K1
designed (two rounds). K1 parts 0 and 1 on `k1-wip` overnight (to 11-26 01:36); 11-26 01:36 a resume pointer.

**2026-12-01 (18).** K1 parts 2 to 5 on `k1-wip` (from 11-30 23:49); **K1** squashed 13:05; CI green. K2 designed
(KD 85 to 93; the maintainer: no alias for a plain union, KD 92) and built: **K2** 17:15 (no side branch). K3
designed (KD 95 to 99), approved 19:26.

**2026-12-02 (20).** **K3** 07:55 (from `k3-wip`). K4 designed (KD 116 to 124; the maintainer on
`PackedVectors.d/.N`, `allclose`, `corewise_equal`, KD 117; the backend packing function and the batch's `unpack`,
KD 120; an `adam`-on-manifold investigation, KD 123). Pause 09:45 to 22:44. Design signed off 23:08.

**2026-12-03 (10).** **K4** 16:13 (from `k4-wip`); CI green; K5 designed (KD 141 to 143), approved 17:59. Off the
branch: the matcher (validator) plan committed on `validator-plan` (`89df9995`, 18:19).

**2026-12-04 (15).** **K5** 10:35 (from `k5-wip`). 10:51 KD 159: a third session writes documentation in this tree
(the `howdoi-docs` work, 17:25 to 21:52 on its own branch). K6 designed (KD 160 to 162), approved 12:19. **K6**
23:16 (from `k6-wip`). K7's plan phase begins.

**2026-12-05 (50, plus 3 at 23:13).** K7 design: the reviewer's first look 01:41, revision 0 03:06, the maintainer
withdraws the proposed mechanism ("the plugin withdrawn; the lean design", KD 177, 178), signed off after three
rounds 04:56. **K7** 11:22 (from `k7-wip`); the packing arc complete; CI green; paused at the maintainer's word
(KD 183, 188). Then small pieces ordered by him: the corewise mask (12:12 to 14:41), the doubled `allclose`
(15:21), KD 195 (14:06, the maintainer on process: over-complication from over-satisfied constraints), the carried
frame (17:18), the padding gaps (18:24), `UNIFORM_COREWISE.randn` (19:12), KD 204 (18:39: "you can use judgement
about when to use a reviewer"; the process discussion moves to a new session, `dev/PROCESS_HANDOFF.md`), the
zeroing guidelines drafted (19:36 to 19:57, KD 208 to 212), the `zero_padding` keyword and the contributor page
(21:13), the survey fixes A and B (22:24). Every piece's CI recorded green on both legs. 22:52 the session closed
by the maintainer. 23:13 the two merges (`validator-plan`, `howdoi-docs`).

---

## 2. Commit map

Sizes are `git show --shortstat <hash> -- t3toolbox` and `-- tests` (insertions / deletions); docs and examples
noted where touched. "Suite" is the passed count the commit message (or LOG) records after the slice. Review rounds
are those the commit message names (build reviews; design reviews in the notes column for K).

| Item | Commit(s) | Date | Side branch | `t3toolbox/` +/- | `tests/` +/- | Suite | Notes |
|---|---|---|---|---|---|---|---|
| Part 1 plan | `9f42cab8` (r1) to `fe4be4d9`; approved `ad8c1c79` | 11-16 | — | 0 | 0 | — | 4 review rounds; open points answered `c2c4e222` to `20036812` |
| P0 baseline | `8b57bc1f` | 11-16 23:36 | — | 0 | 0 | 1,407 (5 skipped, 49,058 subtests) | gate script, inventory, 2 review rounds |
| P1 | `3fcfbe72` | 11-17 03:24 | — | +429/-0 | +1160/-0 | 1,442 | `jet_contract`, `GroupLengths` (additive) |
| P2 | `a38d1a3a` | 11-17 09:57 | — | +3524/-72 | +1684/-3 | 1,501 | `sampling_definitions.py`; `dense_apply`, `dense_entries` |
| P3 | `625d3ba3` | 11-17 12:51 | — | +2012/-1 | +1802/-1 | 1,580 | `jets.py`, `data_preparation.py` |
| P4 | `59917252` | 11-17 15:14 | — | +554/-32 | +1058/-0 | 1,632 | frame / centers consistency residuals |
| jet-group plan | `a69e497f` to `48a1af48`; signed off `96196427` | 11-17 / 11-19 | — | 0 | 0 | — | 3 critic rounds |
| P4a | `45a92b1f` | 11-19 14:08 | — | +392/-268 | +1146/-700 | 1,647 | 2 rounds |
| P4b | `d26f1d4c` | 11-19 15:39 | — | +427/-194 | +375/-136 | 1,657 | 2 rounds; floor hang fixed |
| P4c | `5a102126` | 11-19 17:17 | — | +395/-330 | +651/-444 | 1,660 | 1 round |
| P4d | `53d525fb` | 11-19 19:18 | — | +685/-587 | +750/-574 | 1,662 | 1 round |
| P5 | `9a94b887` | 11-20 02:57 | — | +945/-53 | +997/-7 | 1,706 | 2 rounds; `sampling_variables.py`, `sampling_steps.py` |
| P6 | `3cae91e5` | 11-20 04:07 | — | +344/-63 | +533/-55 | 1,715 | 1 round |
| P7 | `2aee3c1d` | 11-20 05:12 | — | +325/-35 | +303/-30 | 1,722 | 1 round |
| P8 | `c0bae86b` | 11-20 06:33 | — | +574/-118 | +452/-66 | 1,734 | 1 round |
| P9a | `81e1174a` | 11-20 07:59 | — | +533/-158 | +548/-19 | 1,755 | 1 round |
| P9b | `9c8bab25` | 11-20 09:21 | — | +206/-36 | +413/-13 | 1,770 | 2 rounds |
| P10 | `fcb20bcd` | 11-20 14:15 | — | +214/-23 | +478/-26 | 1,782 | 1 round |
| P11 | `e34f7ca7` | 11-20 17:13 | — | +241/-34 | +580/-2 | 1,800 | 2 rounds |
| P12a | `5905b733` | 11-20 22:49 | — | +600/-846 | +635/-102 | 1,816 | 2 rounds |
| P12b | `df7422eb` | 11-21 00:21 | — | +397/-169 | +361/-15 | 1,824 | 1 round |
| P13a | `986247bb` | 11-21 01:56 | — | +622/-208 | +414/-101 | 1,835 | 1 round |
| P13b | `d1a4335c` | 11-21 03:30 | — | +18/-803 | +313/-157 | 1,836 | 1 round; docs +17/-258, examples +74/-71 |
| P14 | `ea20b9b0` | 11-21 06:41 | — | +416/-13 | +509/-1 | 1,852 | 2 rounds |
| P15 | `70489fe6` | 11-21 08:37 | — | +45/-18 | +122/-27 | 1,854 | 2 rounds |
| P14b | `959eb70b` | 11-21 13:36 | — | +156/-68 | +125/-36 | 1,857 | 1 round; landed after P15 |
| P16 | `eb4d5732` | 11-21 23:05 | `p16-wip` (28 commits) | +1863/-1999 | +4001/-2532 | 1,897 | four reviewed parts; docs +21/-19, examples +30/-28 |
| data-metric plan | `aaee0b04` (draft) to `f3d1e827` | 11-21 / 11-22 | — | 0 | 0 | — | review r1 to r5 |
| M0 | `64465d8b` | 11-22 15:50 | — | +522/-520 | +364/-339 | 1,898 | 1 round; docs +24/-9 |
| M1 | `c16aa640` | 11-22 17:24 | — | +345/-113 | +731/-161 | 1,918 | 2 rounds; docs +21 |
| M2 | `68c10621` | 11-23 00:34 | `m2-wip` (14) | +942/-484 | +2075/-295 | 1,954 | five reviewed parts; docs +8/-5 |
| M3 | `4e918692` | 11-23 03:05 | — | +170/-102 | +509/-88 | 1,960 | 1 round; examples +6/-7 |
| M4 | `2ac0013c` | 11-23 04:25 | — | +378/-339 | +451/-131 | 1,965 | 1 round; examples +4 |
| M5 | `fa72e22a` | 11-23 05:57 | — | +501/-403 | +499/-4 | 1,979 | 1 round; comments only; docs +10/-6 |
| packing investigation | `3375d213` | 11-24 14:46 | — | +21/-0 (`jets.py` doctest) | 0 | — | the direct edit, section 5 |
| packing plan | `1eda7fc8` | 11-25 16:20 | — | 0 | 0 | — | reviewed and signed off |
| K0 | `282b46a9` | 11-25 20:46 | — | +70/-7194 | +298/-4239 | 1,882 | design 3 rounds; build 2 rounds; docs +1/-11 |
| K1 | `6229d101` | 12-01 13:05 | `k1-wip` (32) | +2329/-1671 | +2859/-1596 | 1,898 | design 2 rounds; six reviewed parts; docs +29/-25, examples +12/-10 |
| K2 | `8771fe33` | 12-01 17:15 | — | +994/-205 | +857/-7 | 1,939 | design 3 review files; `packing.py` |
| K3 | `13439805` | 12-02 07:55 | `k3-wip` (29) | +1026/-637 | +1084/-560 | 1,946 | parts T, A; docs +87/-4, examples +7/-7, README |
| K4 | `614676f9` | 12-03 16:13 | `k4-wip` (33) | +1274/-297 | +1693/-225 | 1,991 | design 2 rounds; parts A, T, R; docs +102/-16 |
| K5 | `9bf45937` | 12-04 10:35 | `k5-wip` (40) | +719/-521 | +1487/-184 | 2,034 | design 1 round; three parts; docs +23/-27 |
| K6 | `e2dbba9b` | 12-04 23:16 | `k6-wip` (27) | +1085/-550 | +1289/-383 | 2,047 | design 2 rounds; three parts; docs +17/-14, examples +34/-28 |
| K7 | `37415450` | 12-05 11:22 | `k7-wip` (18) | +145/-54 | +1254/-49 | 2,073 | design 3 rounds (after a redesign); docs +57/-6 |
| corewise mask | `8cea63d9` | 12-05 14:41 | `corewise-mask` (10) | +166/-89 | +239/-8 | 2,083 | plan reviewed; one review of the diff; docs +5/-2 |
| doubled `allclose` | `ba58cc4a` | 12-05 15:21 | `allclose-fix` (5) | +12/-49 | +89/-0 | 2,088 | one review |
| carried frame | `99f0d17a` | 12-05 17:18 | `carried-frame` (5) | +8/-4 | +72/-0 | 2,092 | read by the orchestrator only (KD 202) |
| padding gaps | `d8bc281f` | 12-05 18:24 | `padding-gaps` (4) | +48/-18 | +32/-13 | 2,092 | read by the orchestrator only (KD 203) |
| `randn` zero padding | `402ee628` | 12-05 19:12 | `randn-padding` (5) | +3/-2 | +22/-1 | 2,093 | no reviewing agent (KD 206) |
| `zero_padding` keyword + guidelines page | `6ade2284` | 12-05 21:13 | `randn-keyword` (13) | +71/-32 | +83/-7 | 2,095 | no reviewing agent (KD 221); docs +106 |
| survey fixes A, B | `b58752e3` | 12-05 22:24 | `padding-ab` (3) | +15/-8 | +46/-0 | 2,097 (96,330 subtests) | no reviewing agent (KD 222) |

Test-only commits outside the slices (CI fixes): `3ccff5da` (11-19, +3/-3), `50346a1d` (11-19, +1/-1), `94613e3f`
(11-20, +80: the `subTest` guard, `tests/conftest.py`, `tests/test_conftest_guard.py`), `25fdfed1` (11-21, +34/-16:
P16's float32 rounding-gate test; `P16_CI_FIX.md`), `66bdbc1c` (11-23, +32/-16: four curvature tests decided at
rounding level; `M2_CI_FIX.md`).

Merges added after `ae7db51d`: `2200e159` (`validator-plan`, 1 commit `89df9995`, 89 files, +43,963, all in
`dev/validator/`) and `8530f679` (`howdoi-docs`, 5 commits `f3192798` to `fab5cce3`, 12-04 17:25 to 12-05 02:19;
264 files, +31,462: `docs/howdoi/` 22 files +16,053 incl. `docs/contributor/howdoi_pages.md`, `examples/howdoi/` 145
files +6,251, `dev/howdoi/` 96 files +9,158). Neither touches `t3toolbox/` or `tests/`.

---

## 3. What changed in the library, from the code's side

### Totals, `v2026.5.0` to `ae7db51d`

| Path | Files changed | Insertions | Deletions |
|---|---|---|---|
| `t3toolbox/` | 38 | 18,914 | 11,573 |
| `tests/` | 74 (37 added, 5 deleted, 32 modified) | 28,951 | 6,731 |
| `docs/` | 15 (1 added, 1 deleted) | 468 | 342 |
| `examples/` | 11 | 128 | 112 |
| `README.md` / `CLAUDE.md` | 1 / 1 | 1 / 12 | 1 / 0 |
| `dev/` | 1,589 | 252,390 | 16 |

Library: 55 -> 60 `.py` files, 45,935 -> 53,276 lines. Tests: 55 -> 87 `.py` files, 39,360 -> 61,580 lines.
`CHANGELOG.md` and `docs/release_notes.md` are unchanged on the branch.

**Test count.** Release baseline (P0): 1,407 passed, 5 skipped, 49,058 subtests. Last recorded (`b58752e3`, LOG
around line 2061): **2,097 passed, 7 skipped, 1 xfailed, 96,330 subtests**; slow tier 52 passed. The xfail (from
P1) marks the contraction order inside a step on numpy, deferred to Part 2. The count fell once, at K0 (1,979 ->
1,882: 98 tests deleted with the old kernels).

### Modules (`git diff --name-status`): six added, one deleted, none renamed

| Module | Lines | What it is (module docstring) | Slice |
|---|---|---|---|
| `backend/sampling_definitions.py` | 3,473 | the sampling variables by their definitions: one slow, dense function per variable; a reference for tests and users | P2, P4c |
| `backend/sampling_variables.py` | 2,334 | the engine: every sampling variable from one declared graph (`Rule` rows), each computed once, only what is asked | P5 to P11 |
| `backend/jets.py` | 1,849 | jets of the sampling outputs: the dual jet, derivative data, input jets, the per-kind data metric | P3, P4d, M1, K1, K6 |
| `backend/sampling_steps.py` | 1,124 | private: the step functions (one site, one `jet_contract` literal per term) and sweep start values | P5 to P9 |
| `backend/data_preparation.py` | 1,122 | preparing data before a fit: block norms, the equalizing weight, rescaling of directions and coordinates | P3, P4d, K6 |
| `backend/packing.py` | 948 | the two forms of a per-mode object, the conversions, the checkers of the ragged form | K2 |
| `backend/sampling_derivatives.py` | deleted (3,535) | the old jet kernels | K0 |

Largest changes in existing modules: `backend/probing.py` +475/-1753 (1,949 -> 671 lines), `fitting.py`
+1024/-752, `backend/optimizers.py` +772/-554, `backend/fitting.py` +697/-699 (the kinds replaced by the oracle),
`uniform_tucker_tensor_train.py` +682/-250, `backend/contractions.py` +553 (additions only), `backend/ut3_sampling.py`
641 -> 334 lines, `backend/utv_sampling.py` 567 -> 170, `backend/uniform_fitting.py` 547 -> 173.

### Public names, by `__all__` (v2026.5.0 -> `ae7db51d`)

**Removed (the old sampling and fitting layer):**
- `backend/sampling_derivatives.py`: all 57 names (`t3_/tv_{probe,apply,entries}_derivatives[_transpose]`,
  `*_corewise_derivatives_{transpose,hessian}[_from_sweep]`, `compute_*_jets`, `assemble_*_jets`,
  `tv_precompute_*_frame_sweep_jets`, `build_input_jets`, `check_perturbation_*`, `dense_*_derivatives`,
  `estimate_chunk_size`, `max_chunk_size_within`).
- `backend/probing.py`: 27 names (`compute_{xi,mu,nu,eta,sigma,tau,...}`, `assemble_*`,
  `tv_precompute_probe_frame_sweep`, `*_from_sweep`). `apply.py`, `entries.py`: the four `*_from_sweep` /
  `tv_precompute_*_frame_sweep` each.
- `backend/ut3_sampling.py`: 15 (`ut3_*_derivatives`, `*_corewise_derivatives_*`, `*_hessian_from_sweep`);
  `backend/utv_sampling.py`: 24 (the derivative forms, `*_from_sweep`, `utv_precompute_*`).
- `backend/fitting.py`: the six old kinds and their machinery, 20 names (`SamplingKind`, `ProbeKind`, `ApplyKind`,
  `EntriesKind`, the three `*DerivativesKind`, `ProbeOutputKind`, `ScalarOutputKind`, `PROBE`, `APPLY`, `ENTRIES`,
  `probe_kind`, `*_derivatives_kind`, `block_sumsq_over_*`, `sumsq_over_*`).
- `backend/uniform_fitting.py`: 11 (the six `Uniform*Kind`, `uniform_sampling_kind`, `uniform_derivatives_kind`,
  `uniform_least_squares_problem`, `pack_sample`, `pack_data`).
- `backend/optimizers.py`: `Problem`, `least_squares_problem`. `backend/ut3_operations.py`: `is_packed`,
  `pack_if_ragged`, `pack_vectors`, `unpack_vectors` (the last two moved to `packing`).
- Frontend: `t3toolbox` and `t3toolbox.fitting` lose the six model factories (`probe_model`, `apply_model`,
  `entries_model`, `*_derivatives_model`); `t3toolbox.optimizers` loses `least_squares_problem`,
  `LeastSquaresSetup`. Methods: `TuckerTensorTrain` and `UniformTuckerTensorTrain` lose six each
  (`{probe,apply,entries}_derivatives`, `*_corewise_derivatives_transpose`); `T3Tangent` and `UT3Tangent` lose six
  each (`*_derivatives`, `*_derivatives_transpose`). The released page `docs/chunking.md` is deleted (P13b).

**Added:**
- The engine: `sampling_variables`, `HeldVariables`, `computed_names`, `frame_form`, `frame_shape`,
  `frame_stack_shape`, `frame_padded_width`. The reference: 37 functions in `sampling_definitions` named as the
  variables (`w`, `xi`, `mu`, `nu`, `eta`, `z`, `r`, `f`, `g`, `Jp`, `Jp_norm_sq`, `JtJp`, `Kp`, the tilde and dot
  variants, `V_tilde`, `H_tilde`, ...).
- Contractions: `GroupLengths`, `jet_contract`. `common.RaggedOrPacked` (a TypeVar: the form passed is the form
  returned).
- `jets` (16): `affine_jet`, `index_to_one_hot`, `{probe,apply,entries}_data_metric`,
  `{probe,apply}_derivatives_to_taylor`, `{probe,apply}_taylor_to_derivatives`, `{probe,apply}_jet_to_dual_jet`,
  `{probe,apply}_dual_jet_to_jet`, `derivative_block_weight_to_taylor`, `prepare_{probe,apply}_derivative_data`.
- `data_preparation` (11): `{probe,apply,entries}_data_block_norms`, `equalizing_weight`,
  `{probe,apply}_rescale_direction`, `{probe,apply}_rescale_coordinates`, `check_coordinate_scales`,
  `t3_unscale_coordinates`, `ut3_unscale_coordinates`.
- `packing` (13): `form_of`, `pack_vectors`, `unpack_vectors`, `pack_index`, `unpack_index`, `check_vectors`,
  `check_index`, `check_{probe,apply,entries}_data`, `check_{probe,apply,entries}_full_weight`.
- Sampling functions per kind (`probing`, `apply`, `entries` now export 8 each): `t3_X_corewise_tangent` and
  `dense_apply` / `dense_entries` new (`dense_probe` rewritten); uniform `ut3_X_corewise_tangent`.
- Fitting: `backend.fitting.LeastSquaresOracle` (`query`) and `LeastSquaresBatch` (kind, order, sample, `y`,
  `block_weight`, `full_weight`, `minibatch_scale`, `drawn_indices`; `data_metric`, `check`, `n_measurements`,
  `take`); `backend.optimizers.Oracle` (the protocol: one operation, `query`, at a frame), `local_model`,
  `point_objective`; `backend.uniform_fitting.pack_batch`; consistency residuals `fv_centers_consistency_residual`,
  `ufv_frame_consistency_residual`, `ufv_centers_consistency_residual`.
- Frontend: top level gains `LeastSquaresBatch`, `LeastSquaresOracle`, `PackedVectors`, `affine_jet`,
  `index_to_one_hot`, `local_model`; `t3toolbox.fitting` exports 25 names (the oracle, the frontend batch with
  `pack`/`unpack`, `local_model`, and the jets / data-preparation helpers). New class `PackedVectors`
  (`pack`, `unpack`, `array`, `mode_sizes`, `d`, `N`, `allclose`, `corewise_equal`). Methods:
  `{probe,apply,entries}_corewise_{tangent,hessian}` and `unscale_coordinates` on both tensor classes;
  `consistency_residual` on `T3Frame` and `UT3Frame`.

**Changed signatures and behaviour not visible in `__all__`** (from the commit messages): the merged sampling
signature "object, sample, what is applied; `order=()`; `sum_over_samples=True`" (P12a, P13a; the transposes'
argument order changed); the transposes' data argument `residual` -> `c` (M4, 42 functions); `weight` -> two weights
`block_weight` and `full_weight`, `M = gamma * block_weight**2 * full_weight**2` (K1); the entries index on the
ragged layer is a tuple of `d` integer arrays, numpy's multi-index (K3); the uniform frontend takes `PackedVectors`
only (K4); the uniform backend takes packed objects only, masks by selection, zero padding out (K5); kind-first
helpers (K6); the geometry protocol's `frame` returns `(frame, centers)` (P15) and `aligned_padded_frame` four
elements (K6); uniform `corewise_equal` reads real slots only, `UT3Variations.randn` zeroes its padding by default
(12-05 pieces). The optimizers still accept the old call form through `_translates` / `_old_*` in
`t3toolbox/optimizers.py` (section header "The old call form (2026.5.0), translated (P16; removed in P17)");
`chunk_size` is accepted there and dropped.

---

## 4. The state of the documentation in the tree

**Pages and examples the refactor changed** (`git diff --name-status v2026.5.0 ae7db51d`, with the slices that
touched each):

| File | Slices |
|---|---|
| `README.md` | K3 (entries index) |
| `docs/getting_started.rst` | K3 |
| `docs/api_reference.rst` | K0 (nine removed names cut) |
| `docs/design_notes.rst` | P13b (the `chunking` link) |
| `docs/contributor_guide.rst` | `6ade2284` (toctree entry) |
| `docs/chunking.md` | deleted, P13b |
| `docs/contributor/padding_zeroing_guidelines.md` | new, `6ade2284` |
| `docs/contributor/signature_style.md` | M1, M5, K1 (the algebraic-type grammar) |
| `docs/contributor/testing_strategy.md` | K7 (the junk rule for uniform code) |
| `docs/aligned_padded_frame.md` | K6 |
| `docs/entries_apply_probe.md` | K3, K4 (the ways of asking for entries, as doctests) |
| `docs/fitting_and_optimization.md` | P13b, P16, M2, K1, K4, K6 |
| `docs/glossary.md` | P13b, M0, M5, K3, K4, K5, K6, corewise mask |
| `docs/naming_conventions.md` | M0, K5 |
| `docs/numerical_contracts.md` | P13b, P16, K1, K6, corewise mask |
| `docs/uniform_equivalence_contract.md` | K4, K5 |
| 11 of 14 `examples/*.py` | P13b, P16, M3, M4, K1, K3, K6 |

These edits were the minimum to keep doctests, pages and examples green; none of the pages was rewritten for the new
interface. Untouched examples: `fit_hilbert_regularized.py`, `fit_hilbert_uniform_newton_cg.py`,
`fit_per_mode_weight_probes.py`. The hand-written module overview in `docs/api_reference.rst` does not mention the
six new backend modules, `LeastSquaresOracle`, `LeastSquaresBatch` or `PackedVectors` (sphinx-autoapi still
generates their pages, `docs/conf.py` line 44). The examples and pages that use the old call form pass only
through the P16 translation, which P17 deletes.

**What P17 and P19 face: references to removed names.** Regex families counted per file over the whole text
(matches, not lines; multi-line calls included). False positives removed: "Problem configuration" comments and
upper-case words in prose ("APPLY-DERIVATIVE", "PROBE measurements"). Families: (a) old derivative methods and kind
strings (`probe_derivatives`, `*_corewise_derivatives_*`); (b) the six model factories; (c) `Problem`,
`least_squares_problem`, `LeastSquaresSetup`; (d) the old kinds (`SamplingKind`, `ProbeKind`, `PROBE`, ...);
(e) chunking (`chunk_size`, `estimate_chunk_size`, `chunking.md`); (f) old kernels (`sampling_derivatives`,
`*_from_sweep`, `compute_*`, `assemble_*`, `build_input_jets`); (g) old packers and sums (`pack_sample`,
`is_packed`, `block_sumsq_over_*`); (h) the old call form (an optimizer called with a kind string, or `kind='...'`).
A family of names added and removed within the branch (`blocks_to_weight`, `check_sample`, bare
`rescale_coordinates`, ...) found nothing.

| File | Total | a | b | c | d | e | f | g | h |
|---|---|---|---|---|---|---|---|---|---|
| `README.md` | 1 | | | | | | | | 1 |
| `docs/getting_started.rst` | 1 | | | | | | | | 1 |
| `docs/user_guide.rst` | 5 | | 3 | 2 | | | | | |
| `docs/fitting_and_optimization.md` | 70 | 17 | 3 | 14 | 15 | 2 | 2 | | 17 |
| `docs/glossary.md` | 17 | 2 | | 5 | 2 | 4 | 4 | | |
| `docs/naming_conventions.md` | 16 | 1 | | 3 | 1 | | 10 | 1 | |
| `docs/entries_apply_probe.md` | 13 | | | | | | 13 | | |
| `docs/sharing.md` | 1 | | | | | | | | 1 |
| `docs/transposes.md` | 1 | | | | | | 1 | | |
| `docs/reading_signatures.md` | 1 | | | | | | 1 | | |
| `docs/uniform_equivalence_contract.md` | 1 | | | | | | | 1 | |
| `docs/release_notes.md` (history; may stay) | 21 | | 1 | 3 | 9 | 5 | 3 | | |
| `docs/contributor/*.md` (15 files) | 53 | 8 | | 15 | 9 | 6 | 15 | | |
| `examples/*.py` (8 files) | 27 | 14 | 2 | | | | | | 11 |

The contributor pages with hits: `curvature_internals.md` 11, `parameters_not_closures.md` 11 (its worked example
of the `dc.replace(APPLY, ...)` miscompile), `deferred_and_rejected.md` 7, `fitting_internals.md` 5,
`scan_body_principles.md` 5, `verification_records.md` 3, `padded_frame_internals.md` 2,
`precompute_and_caching.md` 2, and one each in `ambient_derivative_transpose_note.md`, `batching_internals.md`,
`numerical_contract_catalog.md`, `refactoring_methodology.md`, `sharing_internals.md`, `signature_style.md`,
`uniform_internals.md`. The examples: `fit_probe_display.py` 7, `fit_hilbert_from_apply_derivatives_topt.py` 5,
`fit_hilbert_uniform_probe_derivatives_newton_cg.py` 5, `fit_hilbert_uniform_newton_cg.py` 3,
`fit_per_mode_weight_probes.py` 3, `fit_shared_factors_jetted_probes.py` 2, `fit_hilbert_from_apply_derivatives.py`
1 (a comment), `fit_hilbert_regularized.py` 1. The old call form is live code in README line 87,
`getting_started.rst` line 108, `sharing.md` line 123, and the eight examples above; deleting the translation in P17
breaks each. In total: 148 matches in top-level docs and README (127 without the release notes), 53 in the
contributor guide, 27 in the examples. The counts miss what no name reveals: pages that show the 2026.5.0 entries
index as one array, a uniform call given a ragged sample, or a single `weight=`.

The twenty "How do I ...?" pages merged at 23:13 (`docs/howdoi/`, orphan, not in the toctree or CI) have no match;
they do not cover sampling or fitting.

---

## 5. Oddities

1. **Branches changed during this survey.** Besides the two merges (above), the local side branches were deleted
   between this survey's first and later commands. `k1-wip`, `k3-wip` to `k7-wip`, `corewise-mask`,
   `allclose-fix`, `carried-frame`, `padding-gaps`, `randn-padding`, `randn-keyword`, `padding-ab`, `howdoi-docs`
   and `validator-plan` remain on `origin`. **`p16-wip` (tip `572de7b1`) and `m2-wip` (tip `35a5421a`) were never
   pushed:** they now exist only as unreachable objects and will be lost at the next `git gc`. The record of P16's
   four parts and M2's five parts on those branches survives only in the squash commits and in `dev/`. There is
   no `k0-wip` or `k2-wip`; K0, K2, M3 to M5 and all P slices except P16 were built on `graded-messages` itself.
2. **The one direct library edit.** `3375d213` (11-24, a `dev:` commit) added a 21-line doctest to
   `backend/jets.py::data_metric`, showing a silent wrong answer (a packed weight with a mode axis of 1 broadcast
   over the modes). Its message: "Added outside the review process, allowed once by Nick, for him to verify." K1
   (`6229d101`) deleted `data_metric` (split by kind) and replaced the doctest; the case is now refused
   (`probe_data_metric` doctest, `jets.py` around line 1012). Nothing of the direct edit remains.
3. **History rewritten on 11-16.** `be0248a2` and `4aebc1c8`: the branch's first 77 commits, then also `main`'s
   last two, were re-authored to NickAlger (trees, dates, messages unchanged); 112 citations and four file names in
   `dev/graded_messages/` were updated; `dev/graded_messages/COMMIT_HASH_MAP_2026-11-16.md` maps the original,
   intermediate and present hashes of all 81 commits. Any hash in a note written before 11-16 17:18 that does not
   resolve should be looked up there.
4. **P20 was done early, as K0.** The Part 1 plan's slice table (`dev/graded_messages/PART1_PLAN.md` line 1306)
   still lists P20 "the deletion of the old kernels; `t3_corewise_frame` deleted if unused, after the maintainer is
   consulted". K0 deleted the old kernels and the bridge tests the P4c / P6 messages say "deleted in P20"
   (`tests/bridge/test_old_kernels_bridge.py`). `t3_corewise_frame` / `ut3_corewise_frame` still exist and are used
   (`manifold.py` 1408, `uniform_manifold.py` 1176, `fitting.py` 1025 and 1027); the plan's question about them is
   not visibly closed in git.
5. **Order and splits.** P14b landed after P15; P9, P12 and P13 were split into a/b; P4 was followed by the inserted
   P4a to P4d. Subjects change style: "graded messages P1:" to "P4:", then "P4a:" onward.
6. **Test-only commits outside slices** (listed in section 2): two `subTest`-label fixes after floor-leg CI
   failures, the `conftest.py` guard (approved at a pause), and two CI fixes written by agents with records
   `P16_CI_FIX.md` and `M2_CI_FIX.md` (the rule "change the run, not the tolerance", LOG around line 1470). No
   review is named in those commits.
7. **The process lightened on 12-05.** The corewise mask and the `allclose` fix had a reviewing agent. The carried
   frame (17:18) and the padding gaps (18:24) were "reviewed by the orchestrator reading the diff ... no reviewing
   agent" (KD 202, 203), *before* the maintainer's permission at 18:39 ("you can use judgement about when to use a
   reviewer", KD 204). The later three pieces had no reviewing agent under that permission; KD 221 and 222 cite it
   as "entry 205", which is in fact the `model.batch` entry (the permission is KD 204).
8. **CLAUDE.md is stale.** Its Current-state block (branch commit `1eda7fc8`) still says the packing sub-arc is
   "planned and signed off ..., not built: start at `K_ORCHESTRATOR_HANDOFF.md`", and "P17 is next" after the
   packing plan. K0 to K7 and the 12-05 pieces are built. The last commit to `CLAUDE.md` is that one (11-25).
9. **Released behaviour changed without a changelog entry.** `CHANGELOG.md` and `docs/release_notes.md` are
   untouched; LOG marks the entries as "Carried for P19" (e.g. LOG around lines 2046 and 2061). Changes to released
   behaviour include: the six model factories and `least_squares_problem` gone; the 24 `*_derivatives*` methods
   gone; `docs/chunking.md` gone; the entries index form (K3); the uniform frontend's forms (K4); uniform
   `corewise_equal` (12-05); `UT3Variations.randn` padding; `UNIFORM_COREWISE.project` no longer returning the given
   object (KD 203); `T3Frame` / `T3Variations` / `UT3Variations.allclose` now symmetric with a dtype-dependent `rtol`
   (`ba58cc4a`: the definitions added in 2026.2.0 were dead code, shadowed by older duplicates).
10. **The translation accepts more than 2026.5.0 did.** K3: in the old call form, a tuple or nested-list entries
    index, "which 2026.5.0 failed on, now runs"; K1 restored packed probe data on a uniform start, which the
    branch had refused since P16.
11. **Times corrected after the fact.** Several commits only fix times written into the logs (`7af9ecab`,
    `f68699e6`, `3b971080`, `569baaa6`, `b7f54141`, `f91c5886`); the logs' times were written from memory and later
    checked against the clock.
12. **Notes left in the code for P19** (found while reading, from KD 203): `utv_to_ut3`'s docstring says the
    appended boundary mask slots are "FULL ones" where the code appends zeros.
13. **Untracked files at the start of the session**, not on any branch: `dev/check_t3svd_retraction_second_order.py`
    and `release_notes_2026.{3,4,5}.0.md` at the repository root. The `dev/howdoi/`, `dev/validator/`,
    `docs/howdoi/`, `examples/howdoi/` and `docs/contributor/howdoi_pages.md` entries of the session's starting git
    status were untracked copies of what the 23:13 merges then brought in. Older branches unrelated to the refactor
    also remain: `optimization-layer-value-typed` (local and origin), `origin/review-2026-08-22`.
14. **Scale.** `dev/` grew by 1,589 files and 252,390 lines on the branch (before the merges added 185 files more),
    against 18,914 inserted lines of library code. K slices took about a day each (12-01 to 12-05); KD 195 records
    the maintainer's view that this was "a few slices of a few hours each" stretched into a week.
