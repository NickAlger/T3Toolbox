NOT YET (no blocking finding; four should-fix findings, F1 to F4, all small)

# K5 design review, round 1

Reviewer (Claude), 2026-12-03, about 17:40 to 18:40 CT. Reviewed: `K5_DESIGN_NOTE.md` (revision 0), `k5/prose_edits.md`
(§0 to §3 read closely, §4 to §6 by search), and the prototype (`remake_proto.sh DIR r1`, then `partT_shim.py DIR`).
I had written my own first look before seeing the note: `k5/REVIEWER_PRENOTES.md` and `k5/reviewer_tools/`. I ran my
tools on the note's prototype; the records are in `scratchpad/k5_reviewer/out/*proto*`. I did not run the suite.

**The design is right.** It answers every question of my prenotes, mostly the way I would have. The masking it
designs is complete in every configuration I could build, and the prototype shows it. What is left are four texts or
lists to correct, and five minor points.

## 1. The checks I ran on the note's prototype

| check | result |
|---|---|
| My junk matrix (`k5_junk_matrix.py`, 1,857 rows, built independently of the note's) | engine 444 / 444 clean, held 444 / 444, twins 822 / 822, oracle 84 / 84. Today these were 150, 148, 292 and 28. Not clean: `ut3_unscale_coordinates`' TT supercore passes its junk through (F3), and the `'w'` echo of the cast block is float64 against a float32 clean call (D2's choice, accepted) |
| **Is selection complete? The library's own covering design with `inf` and `nan`** | I ran `test_sampling_uniform.py`'s `TestEquivalence` and `TestHeld` (heterogeneous masks across `C`, `K`, TT tails at both ends, padding one wider, jet sizes that differ by mode, `sum_over_samples=False`) with `GARBAGE` set to `inf` and then `nan`. On the prototype: all 2,617 subtests pass at each value. On a copy of today's tree with `inf`: 2,599 subtest failures, so this control bites. |
| The same under `jit`, in float32, and `jax.grad` | probe `f, g, JtJp, Kp, w, z, r_block_sumsq, Jp_norm_sq`, with `inf`, `nan` and `1e30` in every padding of every input: finite, and bitwise the call with zero padding, eager and jitted. `grad` of `f` with respect to `y` with `inf` in its padding: finite, and exactly zero in the padding. |
| My values record (`k5_values.py`, 550 arrays, two seeds, the engine, the twins, `query`, unscale) | 530 bitwise; 12 differ only in signed zeros; **8 rounding, all `f` (the engine's probe `f`, and `query`'s `f` and `f_resolution`), worst 2.2e-16**; none differ otherwise. This agrees with the note's §2.5. |
| My refusal table (`k5_refusals.py`, 58 refusal rows and 7 acceptance rows) | **61 of 65 pass** (today: 11). E12 and E13 fail: F5. E16 fails: F1. U10 (S1) fails only because S1 is not in the prototype; it is designed. |
| My released rows (`k5_released.py`) against today | only the expected changes. The four `ut3_operations` names and `pack_sample` become `AttributeError`s. The ragged sample, the tuple index and the list index become `TypeError`s naming the packer. **The released silent case of my prenotes is closed:** a ragged sample of the wrong widths (rows R24, B3, B4) is now a `TypeError`, and no packing path is left on the uniform backend. |
| The note's gate (`gate_program_size.py`) on the floor's environment (`tttt`: Python 3.9, jax 0.4.30) | 0 of 16 cases grow. The gate holds on the floor too. |

## 2. Findings

### F1 (should fix). A `PackedVectors` given where one array is due is told to pack it

- **Place:** prose §0 rows E1 to E4, E8 to E10 and S2, against the note's §3.2: "a `PackedVectors` anywhere one array
  is due named as such (its `.array` is the packed array)".
- **Evidence:** only E7, the held-variable row, has those words. On the prototype, `sampling_variables('probe', frame,
  pv, ...)` with a `PackedVectors` `pv` says "...; got a PackedVectors; pack them with packing.pack_vectors(ww, N=7)".
  That advice is wrong: the object is packed already, and its `.array` is what is due. (My row E16; the frontend
  never passes one, but a backend user holding the frontend's object will.)
- **Resolve:** one ending for every packed-only refusal, the mirror of K4's `_ragged_refusal_end`: "got a
  PackedVectors (its .array is the packed array)". Write it in the table's rows, and add a row to test item 10 for
  each argument.

### F2 (should fix). The rounding class is wider than what was measured

- **Place:** note §2.5, "How the build's battery compares". It names `f`, `r_block_sumsq`, `Jp_norm_sq`,
  `f_resolution`, `y_block_sumsq`, "and what `w_tilde` seeds: `g`, `JtJp`, `V_tilde`, `H_tilde` and their twins", at a
  relative bound of 1e-13.
- **Evidence:** the note's own record has exactly `f` and `Jp_norm_sq` of the probe kind in the rounding class (16
  arrays). Mine has `f` and `query`'s `f` and `f_resolution` (8 arrays). Everything `w_tilde` seeds is bitwise or
  signed-zero-only in both records, as it must be: `w_tilde_step` is elementwise, and only the sums are regrouped.
- **Why it matters:** listing the adjoint outputs would let a misplaced block weight in the new packed `w_tilde` hide
  below 1e-13 on a small case.
- **Resolve:** restrict the class to the keys that read the regrouped sums (`f`, `Jp_norm_sq`, `f_resolution`, the
  oracle's `f`, and the optimizers' losses downstream of them), and hold every other key to equal values.
- **With this, one part S is right** (the orchestrator's question). A part of its own for the single operations would
  only buy attribution of rounding, and a battery classed by key gives that already. The cost of the split is one more
  part and one more review. I withdraw my prenotes' suggestion.

### F3 (should fix, or a ruling). `ut3_unscale_coordinates` returns the TT supercore's junk

- **Place:** note §3.6, "The TT supercore, the shape and the masks are returned as given."
- **Evidence:** my matrix's `G` rows on the prototype: finite junk gives `ok/NZ`, `inf` and `nan` give `ok/NF`, in
  the TT output's padding.
- **Why:** the plan's K5 tests require "exact zero in every output's padding". G2 says the functions that hold the
  masks give canonical output, the echoes of inputs included (the note itself masks the `'w'` echo for this reason).
  `ut3_unscale_coordinates` holds the point's masks.
- **Resolve:** select the TT supercore with the point's TT mask too: one `where`, and a row in test item 8.
- **For the orchestrator, if the implementer prefers the pass-through:** then the docstring says that the TT
  supercore is returned as given, junk included, and the plan's line is ruled not to cover it.

### F4 (should fix). The gap that stays open by design is not said plainly where a backend user reads

- **Place:** prose §2 (the twins' module docstrings) and §3 (the engine's "The uniform layout" paragraph).
- **Evidence:** the texts give the workflow ("check the ragged data..., pack once..."). No text says what happens
  when that step is skipped: a packed array built for other mode sizes at the same `N` is accepted with no error. Its
  real slots are read against the tensor's mode sizes: the coordinates beyond `N_i` are dropped, and missing ones are
  read as zero. This is G1 (the plan's §1.2); K4 closed it on the frontend with `PackedVectors`.
- **Resolve:** one sentence in each of the two places: "A packed array carries no widths: one packed for other mode
  sizes at the same `N` is accepted and read wrongly; check the ragged data first (`packing`'s checkers), or use the
  frontend's `PackedVectors`."

### F5 (minor). The prototype reads `K` before the reader refuses a ragged direction

- **Evidence:** my rows E12 and E13 give `variations` (and `core_directions`) as tuples of `d` cores of their ragged
  sizes. On the prototype, `_read_K` (inside `_read_setting`) calls `np.shape` on the tuple first, so numpy's raw
  `ValueError` ("setting an array element with a sequence ... inhomogeneous shape") comes out instead of E8 or E9. The
  tuple of padded-size cores (E15) is refused correctly.
- **The note is right** (§3.2: the reader runs "before the setting is read"); the prototype deviates.
- **Resolve:** in the build, the reader comes first, and item 10's E8 and E9 rows use cores of their ragged sizes, not
  only padded ones.

### F6 (minor). One check of the packed data-space steps against the dense reference, with coinciding sizes

- **Evidence:** item 1's oracle is the ragged engine. The ragged loop and the new packed operation share `jets._metric`
  (D12), so a left-alignment error in `_metric` would make both wrong together. K1 pinned `_metric` against loops, and
  one engine-against-reference case with both weights exists on the ragged layer. The packed route, with a whole
  `(d,) + F` table against `(d,) + F + W + [K] + C + (N,)`, has no independent oracle.
- **Resolve:** one uniform case of the engine against `sampling_definitions` (`f`, `r_block_sumsq`, `g`, `Jp_norm_sq`)
  with both weights, `K` and `C` present, and sizes that coincide so that a swap cannot pass (`d = n + 1`, `W` of size
  `d`, `K` of size `d`).

### F7 (minor). The gate's jaxpr count

- **Evidence:** the record counts top-level equations only (`xi` 4, `z` 38). A per-mode loop nested inside a
  sub-jaxpr would not show.
- **Resolve:** count recursively through every sub-jaxpr. My prenotes' counter does this, `xi` 82 → 126 today. The
  bar stays equality at `d = 3` and `5`.
- **On my W point:** the note's points are all at `W = (3,)`. That is fine for the `d` bar: the counts are equal
  across `d` there, and I measured the same on both environments. `W = 3` only misleads a comparison across `W`,
  which the gate does not make; if one is ever added, it should use `W >= 5`.

### F8 (minor). `TestKpAtTTSlack`'s negative controls with non-finite junk

- **Evidence:** with `GARBAGE` set to `inf` or `nan` on the prototype, its two controls ("without the ... masks the
  padding is not zero") fail.
- **Resolve:** when item 1's `junk` parameter reaches `UniformCase`, the controls keep finite junk, and the build
  states this in their docstrings. It is also one of the opt-outs K7's hostile default will need, so say so in the
  "left for K7" paragraph.

### F9 (minor, on O3). A cheaper junk matrix

- **Measured:** `TestEquivalence` and `TestHeld` take about 32 s per junk value on this laptop.
- **Suggestion:** one hostile run that writes `+inf`, `-inf` and `nan` into different padded slots of the same call
  (by the sign and size of a normal draw), plus the finite run. That is twice today's time, not three times, with the
  same coverage: a selection that let any of the three through fails it.

## 3. Point by point: the orchestrator's questions

1. **My prenotes against the note.**
   - Every risk and question of my §7 is answered, except where F1 to F6 say otherwise.
   - My scan's numbers differ from the note's only in scope. I count 92 container-type reads in 12 backend modules;
     the note counts 95 in 16. Same sites, no omission found.
   - My released rows agree with its §3.10.
   - My refusal rows agree with its table but for F1 and F5. The note refuses more than I listed (E14, the packed
     sample with too few axes; W1, the batch's `_W`; F1, `frame_padded_width` of a ragged frame), and rightly.
2. **The engine's contract for a backend user.** Packed only; each refusal names its fix and the width (`N=<N>`
   read by `frame_padded_width`). One check per object per path: D5 removes the engine's second statement of the
   rules, and D9 keeps the frontend's `N` comparison as a deliberate second statement, argued. What stays open: F4.
3. **The gate.** Points `d = 3, 5` (8 as a check); the measure is both the compiled count and the recursive traced
   count (F7); the bar is equality; it holds on the floor. **O4: accept**, a permanent test in `test_dispatch.py`.
4. **Open points.**
   - **O1 (the maintainer's): confirm** `sampling_variables.frame_padded_width(frame) -> int`, a `TypeError` on a
     ragged frame. Only the Tucker-shaped supercores carry `N` (`D`, or `B` of a point; the directions are checked
     against it), so stores of different widths cannot occur: it reads `frame[0].shape[-1]`. Each refusal names it
     (prose E1, E3 to E5, S2).
   - **O2: accept.** The note measured one node, two rows, that match the old prefix.
   - **O3:** F9.
   - **O5: accept** the refusal of a packed or mixed batch by `pack_batch`. It is not released (P16's function); it
     is G3, and it matches the frontend's `pack()`.
5. **What K1 to K4 left to K5.**
   - The note's §3.9 is complete against the log's lists and the decisions I checked (11, 18, 43, 64, 85, 87, 91, 97,
     106, 121, 134).
   - Its split of decision 134's C5 is right: the engine's part and the batch's `_W` here; `jets`' helpers in K6 with
     their rewrite; the old form's entries index in P17 with the translation's deletion.
6. **The texts.**
   - §0 to §3 are written in full, and the changed doctests were run on the prototype.
   - §4 and §5 are exact replacements; that is enough for review.
   - Before sign-off: F1's and F4's words, F3's row, and the note §2.5's restricted list (F2).
   - The new tests' docstrings may be written at the build, as in K3 (they are test texts, not library texts).
7. **The parts.**
   - T, S and R, as designed (F2 settles S).
   - T is convertible on the unchanged library. I checked this: today's backend accepts every packed form (my
     acceptance rows A1 to A7).
   - **My 47 nodes and its 33 measure different things.** My witness, on 7 files, counts nodes that reach what K5
     changes, including 42 that call a deleted name only through the harnesses `_fits.py` and `_derivative_data.py`.
     Those are repointed by T's shim-like conversion and are not red on the prototype. The note's 33 count nodes red
     on the prototype with the shim. Both measures together leave no gap of kind.
   - The node lists are reconciled at the build: my witness over the whole suite is the build review's first long run.
   - K7 keeps the hostile default and the meta-test. K5's `junk` parameter defaults to today's behaviour: right.

## 4. What I ran

- My four tools on the prototype: about 3 minutes.
- `test_sampling_uniform.py -k "TestEquivalence or TestHeld or TestTheIndex or TestKpAtTTSlack"` on the prototype, at
  `inf` and at `nan`.
- The control: the same tests on a scratch copy of today's tree at `inf`.
- A jit, float32 and grad script.
- The note's gate on `tttt`.

No suite run. Nothing is left running. Scratch: `scratchpad/k5_reviewer/` (`proto/`, `headc/`, `out/`). No file in the
repository changed but this review.
