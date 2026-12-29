# New tests for `t3svd`, `ut3svd`, `ut3svd_supercores`

`tests/uniform/test_t3svd.py` (18 tests) and `tests/uniform/test_backend_t3svd.py` (10 tests). Both files together take about 2 s, most of it imports.

What is tested: without caps, the tensor with its open legs, left-orthogonal cores, and ranks and singular values of the unfoldings. With one cap, the
error equals the tail at that edge. With many caps, the error lies between the largest tail and the root of the sum of their squares, and the ranks are
at most the caps and the unfolding ranks. No test compares with the ragged layer.

## Findings

No wrong tensor came from `t3svd` or `ut3svd`. One came from `ut3svd_supercores` (F); its test is marked as an expected failure.

**A. `ut3svd_supercores` truncates the right boundary leg and not the left one.** The docstring says "The boundary legs are kept open". Chain with leg
ranks 3 and 3, interior ranks kept, `C = (SHAPE,) + masks`, relative error of the result read through the legs' own masks:

| ranks in the truncation masks at the bonds | error, `content=None` | error, `content=C` |
|---|---|---|
| (3, 4, 5, 3) | 7e-15 | 2e-15 |
| (1, 4, 5, 3) | 7e-15, but only 1 value of `ss_tt[0]` is reported | the same |
| (3, 4, 5, 1) | 0.68 | 0.68 |

`ut3svd` always passes the legs' full ranks, so it is not affected. The signature (`value='mcr'`) does not say what the two end rows must be. Either the
sweep ignores them, or the signature says that they are the legs' ranks. The tests pass the legs' ranks and assert nothing about other values.

**B. The return of `ut3svd_supercores` has names that nothing defines.** `real='(mm[i], N[i])'`, `mq`: no masks are returned, and `mm`, `mq` are not tied
to `mcn`, `mcr`. They are the truncation masks only where these are at most the ranks of the sweep. With truncation masks above the ranks the tensor is
right, but the cores read through them are not orthonormal (some kept rows are zero). The docstring does not say this, nor how to read the result.

**C. The docstrings do not say what the singular values are under truncation.** `t3svd`: "the singular values at the Tucker edges and at the bonds". With
caps they are neither those of the input nor of the result, but of the partly truncated tensor on the way. The tests assert what follows from that: at
most the input's, at least the result's.

**D. Stale text.** The docstring of `ut3svd` defines it as "matching ragged `t3svd` on real parts" (twice). By the correction in the task this is
no longer the definition.

**E. `docs/contributor/t3svd_verification.md` gives a weaker upper bound than holds for hard caps.** It takes the tails beyond the ranks returned. With
caps, a step discards only what lies beyond the cap, so the tails beyond the caps bound the error too, and are smaller where a returned rank is below its
cap. The tests use the tails beyond the caps. The page warns against tails at ranks other than the returned ones; that warning is about tolerances.

**F. `ut3svd_supercores` returns a wrong tensor when an inner bond has gaps, with `skip_orthogonalization=True` and `content` given.** Found by the reader
(`t3svd_reading.md`, mark 1); my first test missed it, because its seed gave bonds without gaps. On the input of
`test_skip_orthogonalization_with_gaps_at_the_inner_bonds` the relative error is 0.55, and 1e-15 without `content`. `_raw_sweep_step_masks` takes the content
of an inner bond to be its first slots. The first sweep makes that true; without it, it is an assumption. The docstring allows gaps at the legs and is
silent about the inner bonds. Either the sweep reads the masks it is given, or the precondition (`prefix masks`) goes into the signature. `ut3svd` moves the
real slots to the front before it calls the sweep, and is right.

**G. Promises that `t3svd` keeps and its docstring does not make.** A cap of 0 gives the zero tensor. At a boundary leg the singular values stand on the real
slots, the largest on the first (only `ut3svd` says so). The tests assert both.

## What the older tests check and these do not

Added after reading them: a cap of 0; tensors scaled by 1e±30 (single) and 1e±200 (double); factors tied only to rounding; tied modes with real slots in
different places; sharing over a stack with different ranks.

Left out:

- Equality with the ragged layer: dense, ranks, spectra (`TestExactOutputMasks`, `TestUniformShared`, `test_truncation_as_the_ragged_one`, most
  `test_t3svd_*`). Bounds and unfoldings replace it. Hence the exact ranks under several caps are not asserted, only bounded: they are not unique.
- "Bit-identical" results: `sharing=None` against all-singleton labels, and clean against dirty padding. Bits are not asserted, and every input here has
  junk in the padding, except where `ut3svd_supercores` asks for zeros. An all-singleton partition has no test.
- Zeros of `ss_*` beyond the ranks, in `TestUt3svdSupercores`: that is padding.
- `test_t3svd_has_no_rtol_atol`: the absence of an argument.
- Groups that cover all modes, and several groups of more than one mode. The tests have a group of three modes, not adjacent, and a single one.
- `rank_adjustment_sweep`, `squash_tails` and the frames, which appear in the same methods: other families.

## The fault script

After the revision. `t3svd`: every fault seen (`forget:masks`, `ignore:` each of the four options, `force:assume_orthogonal=True`); `nudge` and `junk` green.

`ut3svd`, run on `TestUt3svd`:

| change | result | answer |
|---|---|---|
| `forget:masks`, `ignore:max_tucker_ranks`, `ignore:max_tt_ranks`, `ignore:sharing`, `force:assume_orthogonal=True` | red, seen | |
| `ignore:assume_orthogonal` | green, not seen | no fault: the default does the first sweep, which changes no result on an orthogonal input |
| `nudge` | green, ok | |
| `junk` | green, nothing to change | the script fills only `UT3Supercores`; the tests read results through the masks |

`ut3svd_supercores`, run on `TestUt3svdSupercores`:

| change | result | answer |
|---|---|---|
| `forget:rank_truncation_masks`, `ignore:content`, `force:skip_orthogonalization=True` | red, seen | |
| `ignore:skip_orthogonalization` | red, seen | only because it avoids the bug of F, so that the expected failure passes. With F mended it is no fault, as above |
| `nudge` | green, ok | |
| `junk` | green, nothing to change | as above |

## The guidance page and the reference module

- The bounds table of the guidelines was the most useful part. A row to add: with one cap alone the two bounds meet, so the error is known exactly.
- `dense_element` and `real_blocks` on a stacked T3 without `c` fail inside `np.ix_` ("Cross index must be 1 dimensional"). A line that names `c` would help.
- The reference module has no T3 with tied factors and no orthogonal one. I wrote both, and the orthogonal one and the
  unfolding spectra stand in both files. Other families will need the same.
- The fault script calls `ignore:` a fault also where the default is the more careful algorithm. Its docstring says so, but the exit code is still 1.
- `junk` does nothing for backend functions, whose results are plain tuples.

## The revision after the two readers

`t3svd_faults.md` planted 50 faults, of which 18 were seen by neither file. I ran the revised tests on the same 50 copies: 49 are seen. I also ran both files
at 30 other seeds: no test fails. (The expected failure passes at 3 of them, where the draw has no gaps.)

Changed:

- **The inputs carry more.** The shared factor now belongs to three modes, and one of them alone needs less than the rank of the group. `stacked_t3` has a
  surplus bond on either side. There is a stack of two axes with all ranks 1. The tests of lower rank and of `assume_orthogonal` run with sharing too.
- **One cap** (F): an input where no other rank falls with the capped one. The backend copy of this test is gone (mark 13).
- **New tests**: a cap for each element of a stack of two axes; caps above ranks and widths, with those on the legs; a left-orthogonal input, a single bad
  element and single precision for the two checks; structural refusals of `ut3svd`; the bug of F.
- **Refusals** (mark 8): the group of different sizes and the misfitting caps now meet only the check they are named for.
- **Split or cut** (marks 3, 9, 15): masks from widths and precision; the two numerical checks. The tests that the tensor is kept when a promise is broken are
  gone, since no contract says so. The interval of the group's singular values under caps (F) is gone; the backend test asserts their values (mark 2, now with
  its source, `docs/sharing.md`).
- **Helpers** (marks 10 to 12): `kept` became two functions of one line each, with the ranks written out. The shared input of the backend is a line. `tied_t3`
  no longer draws its junk twice.
- **Reasons** (marks 16, 17): the argument for the reported singular values is now a proof, and the backend states the step that the cited page lacks.

Not taken:

- **`tucker_gaps`**, the one fault still unseen. It moves only the completion of a zero singular direction, and needs together a right-orthogonal input of
  lower rank, gaps on the Tucker edges and none on any inner bond. A test for it would be longer than what it protects.
- **Mark 4**, no signature promises that `t3svd(c x) = c t3svd(x)` at extreme sizes. True, but it is the mathematics, and an older test guards it.
- **Marks 5 and 6**: the claims stay, and the missing promises are finding G.
- **Mark 7**: some caps are still idle. Each bounds test asserts that its largest tail is not small.
- **Mark 14**: the backend repeats claims of the frontend. The guidelines ask for both; the backend's copy is now the shorter one.
- **Mark 20**: two groups, all modes in one group, all singletons. No planted fault needs them beyond the group of three.
