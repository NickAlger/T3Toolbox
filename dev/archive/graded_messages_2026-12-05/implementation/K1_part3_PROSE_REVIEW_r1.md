NOT YET

# K1 part 3, prose review, round 1

Reviewer 6 (Claude), 2026-12-01. `k1/prose_edits.md` §2 (2.0 to 2.9) and `K1_part3_PROSE_NOTE.md`, against the tree at
`a6167bdb` (part 2 committed), the design note's §4.4 and §4.5 (approved), the plan's §2.2, §2.3, §3.3, §5 and §12,
and rulings 47 to 50. Static reading, my own scripts, one recording run over the test files (§6). The implementer's
prototype and `part3_check_math.py` were not used as evidence.

**Verdict: NOT YET**, on two should-fix findings (1 and 2), both small text changes. The rest of the texts are sound:
the signatures, the checks, the forms and the dtype rule match the approved design, every before-text is today's
text, and the mathematics holds by my own checks.

## 1. My own mathematics checks

`k1/reviewer_tools/part3_math.py` (new; dense loops; `PYTHONPATH=<tree> python -B part3_math.py`): **35 checks, 0
failed.** Coinciding sizes (`d = 3 = n + 1` at `(2,)`, `W = C = (3,)`, every `N_i = 3`), `K = (2,)`, asymmetric block
tables, a full weight with `W` and `K` of 1.

- **The dual jet** is the metric then the flip: my entry-by-entry definition `dual[k] = b[order-k]**2 f[order-k]**2
  jet[order-k]` equals `flip(_metric(jet_i, b_i, f_i))` per mode, at `(2,)` and `(1, 2)`. Flip-then-weigh differs (the
  table tells them apart).
- **The pairing law:** the corner coefficient `sum_k dual[order-k] a[k]` equals `sum_k M[k] jet[k] a[k]`, keeping
  `K + C`.
- **The inverse** (flip back, divide by `_metric(ones)` at the unflipped slot) gives the jet back.
- **The divisor, `_metric` of ones (P3-1):** over 48 dtype pairings (`r` int64 / float32 / float64; each weight int64,
  float32, float64 or absent), it is **bitwise `b*b * f*f`**, in **the forward metric's dtype in every pairing**, and
  `diag * r` is bitwise the forward metric. So it is exactly the diagonal of `M` as `M` is applied.
- **A zero weight:** the forward map zeroes the slot. The inverse gives `nan` there (`0/0`) for a dual jet made with
  that weight, and `inf` for a nonzero dual jet. A square that underflows (`1e-200` in float64, `1e-23` in float32)
  divides by zero too. The texts say each of these.
- **The `k!`** (apply, `W = (5,)`, at `(3,)`, `(1, 2)`, `(2, 1)`):
  - the misfit in derivatives with `(b_d, f)` equals the misfit in Taylor coefficients with `(k! b_d, f)`: the `k!`
    in the block weight only, once, the full weight unchanged;
  - `k!` in both weights differs;
  - with no weight, the Taylor block weight is the `k!` table;
  - `derivatives_to_taylor` is `/ k!` by its own definition.
- **The relative-weight caution** (finding 1): `1 / |y|` is **not** the same array in the two coordinates. A relative
  weight computed on the **Taylor** data, passed beside the `k!` table, weighs slot `k` by `k!` more than the relative
  misfit, as the text says. One computed on the **derivative** data, passed beside the same table, gives the relative
  misfit of the derivatives exactly. Both checked.

## 2. The texts against the design and the plan

- **Signatures:**
  - all eleven are the note's §4.4 and §4.5 with precise types;
  - `typ.Any` is left only for the probe metric's `r`, its full weight and its return (two forms; K2's `PerSite`),
    which is right;
  - the scale is `Optional[Union[float, NDArray]]`, the entries block weight `Optional[Union[NDArray, float]]`;
  - the converters and the derivative functions are ragged only and fully typed.

  I measured the comment columns: one column per blank-delimited group (53 and 70 in the metrics, 49 and 64 in the
  converters, 56 and 71 in `prepare_*`), and the return lines are aligned with the first group. The house form is
  kept.
- **Checks and forms:**
  - **"What the metrics check"** is §4.4's table exactly, plus P3-3's uniform `TypeError` for a container of the wrong
    kind (accepted).
  - **Forms:** the probe converters and `prepare_probe_derivative_data` are ragged only, and refuse a single array
    naming `unpack_vectors`. `probe_data_metric` takes both forms and refuses a mix. This is the plan's §3.3 and §5.
  - **The dtype rule** is stated once (`probe_data_metric`), and the others point to it. §2.9 commits the inverse to
    cast the dual jet to the metric's dtype, which makes "the converters follow the same rule" true of the inverse
    too.
- **P3-1:** `data_metric` routed through `_metric` is bitwise as claimed. Today's loop and `_metric` cast `r` and the
  weight to the same dtype, square the weight in it, multiply, then cast the scale and multiply last
  (`jets.py:data_metric`, read).

## 3. The examples

I checked the arithmetic by hand or with numpy, not with the prototype:
- the walk-through: `[1, 10, 20, 60]`; the `(1, 2)` tables; the probe tables `[[1,1,2,6],[2,2,4,12]]`;
- the objective identity (`objective(b_d, k! z, y_d) = objective(k! b_d, z, y_d / k!)`);
- the metrics' `9 r`, `4 r`, `[4, 0, 2]`;
- the apply dual jet `[300, 8, 1]`; the two-variable corner; the zero-weight row `[True, False, True]`;
- the packed shapes;
- the trap: E3b's `(2,)` against `d = 2` at `(1,)`.

The APIs they call have the signatures used (`pack_vectors(r)` with `len_P = 0`; `t3_corewise_randn(shape, tucker,
tt)`; `t3_apply_corewise_transpose(x, ww, c, order)`; `t3_probe_corewise_transpose(x, ww, c, order)`). Each shows one
behaviour; each refusal is a traceback with `+IGNORE_EXCEPTION_DETAIL`; every output is marked to be pasted from the
build's run.

## 4. Before-texts, unchanged lines, widths

- The module docstring's before (`jets.py:5-65`) is byte for byte the file at `a6167bdb`. My own `difflib` of the
  after against `jets.py:5-153` finds exactly the unchanged lines §2.1 lists (92 lines, the same set). The walk-through's
  diff is only the new function calls and the words that frame them.
- Every before-block of §2.5 to §2.7 (11 blocks: `check_data`'s signature line, docstring and examples;
  `check_sample`'s and `check_weight`'s sentences; `derivatives_to_taylor`'s and `taylor_to_derivatives`' lines; the
  batch's class bullet and `check`'s docstring) occurs verbatim in the file.
- No after-line is over 120 columns as it will sit (the module docstring's longest is 118).

## 5. The module docstring, read as a user

It reads well, and it keeps what is true and useful of today's text:
- the reading of a probe object along its first axis;
- the type gotcha;
- the entries kind's `()`;
- "call the checker first".

The opening, the two weights and the walk-through are clear. P3-7's paragraph "**The batch's one weight**" is honest
about part 3's tree. Its reduction in part 4 and its deletion in part 5 are written where those parts will find them
(§7's part-4 item; §5's "added by part 3's prose round"). Findings 1 to 3 are the exceptions.

## 6. §2.8: what part 3 turns red

**My scan.** I wanted to know which tests would newly be refused by part 3's `check_data`. I wrote a pytest plugin,
`k1/reviewer_tools/part3_check_data_scan.py`. It wraps `jets._check_of_type_of_z` for `y`, applies part 3's rule after
today's check passes, and records the node.

I ran it on an archive of `a6167bdb` over every test file that reaches `check_data`: those that use the frontend
fitting or optimizers or call a batch's `check`, the oracle sweeps and `test_block_sums` (21 files, `-n 2`).

The run: 19.6 min, 715 passed and part 2's red as expected.

- **5 calls would be newly refused, all in one node:**
  `test_jets.py::TestCheckers::test_check_data_passes_size_1_axes_and_a_mode_leading_array` (`:773`). It is one of the
  `check_data` rows (`:707-788`) that §2.8 has part 3 rewrite.
- **No other node meets a `y` that part 3 refuses at `check_data`:** not through a batch's `check`, the frontend's
  `prepare_batch`, the sweeps, or `test_dispatch`'s jitted checkers.
- `test_jax_absent`'s subprocess is out of a plugin's reach. I read it: its `y` is exact (`:177`).

So **§2.8's "no new red node" holds**. One correction to its reasoning: item 2 (fits whose `y` has a size-1 axis,
refused one step earlier) describes nothing. No fit in these files gives `check_data` such a `y`; part 2's red fits are
red for their weights, or for a `y` that reaches the engine without a `check`. So no cause in part 2's red record moves.
Not a finding; the build's record should not look for moved causes.

**The uses of the removed pair.** A grep of `t3toolbox/`, `tests/`, `docs/`, `examples/` (`.py`, `.md`, `.rst`,
`.tex`) finds the pair only in `jets.py` and in the test files §2.8 lists:
- `test_jets.py` (`TestDualJet`, its module docstring);
- `test_data_metric.py:277` (and its docstring at `:244`, `:262`);
- `test_type_laws.py` (`:93-103`, `:188`, docstring `:12-13`);
- `test_jax_absent.py:183-184`, `:197`;
- `test_dispatch.py:521-523`, `:547-549`, `:556`, `:686-688`, `:708-709`, `:724-727`, `:733`.

One more is not in §2.8: **`test_jets.py:936`** (`TestFrontendReach`) names the two old functions in its list of
names that the frontend must not re-export (finding 5). No page or example uses the pair. `_omega_squared` has no use
outside `jets.py`.

## 7. Findings

1. **Should fix: the relative-weight caution is wrong as written** (§2.1, module docstring, after-lines 531-533).

   > "a full weight that is the same in both coordinates (a relative weight ``1 / abs(y)``, say), passed beside the
   > ``k!`` table ..., weighs slot ``k`` by ``k_1! ... k_m!`` more."

   `1 / abs(y)` is not the same array in the two coordinates: `y_taylor = y_derivatives / k!`, so the two weights
   differ by `k!`. What is the same is the weighted residual `(z - y) / |y|`. The stated outcome holds only for the
   weight computed on the Taylor data. Computed on the derivative data, the same call gives the derivatives' relative
   misfit exactly (§1, both checked). This is the plan's §2.2 caution ("computes a relative full weight **on the
   Taylor data** and also passes the returned `k!` table"), with its condition lost. To resolve, say which `y`:
   - "a relative weight computed on the Taylor data, ``1 / abs(y_taylor)``, passed beside the ``k!`` table ..., weighs
     slot ``k`` by ``k_1! ... k_m!`` more than the relative misfit; computed on the derivative data it gives that
     misfit exactly".

   Related, minor, the same words in four places: "a full weight is the same in both coordinates" (the walk-through,
   `derivative_block_weight_to_taylor`, both `prepare_*`). It is meant as "a full weight chosen for the derivative
   residuals needs no conversion" (true, §1), but beside the caution it reads as the claim refuted above. Suggested
   wording: "a full weight chosen for the derivative residuals is passed as it is: the factorials are constant on a
   block, and the block weight returned carries them".

2. **Should fix: texts that describe part 4's fit on part 3's tree, with no transitional mark.** On part 3's tree a
   batch takes one weight, of the type of `z`. A probe block weight cannot reach a fit at all: `blocks_to_weight`'s
   edge-1 weight is refused at the engine since part 2. An apply one reaches a fit only through `blocks_to_weight`.
   Yet the texts say:
   - the walk-through's Case 3, "the block weight ``t!``, which you then pass to the fit";
   - after Case 2, "in the fit it multiplies the block weight returned";
   - `prepare_probe_derivative_data`, "the block weight returned is the ``k_1! ... k_m!`` table ...: pass it to the
     fit" and "pass it to the fit as it is, where it multiplies the block weight returned";
   - `check_data`, "with a zero block weight on the slots not measured" (a fit's data).

   The orchestrator's rule (ruling 45: a docstring describes the tree of its own part) and this round's brief ("nothing
   anticipates parts 4 and 5 except where a transitional sentence is marked") both apply. To resolve, either:
   - one marked transitional sentence in the paragraph "**The batch's one weight**": "Until the batch takes the two
     weights, a block weight reaches a fit as the batch's weight only through :py:func:`blocks_to_weight`, for the
     apply and entries kinds", which part 4 deletes with the paragraph's reduction (add it to §7's part-4 item); or
   - for the orchestrator: rule that, the branch being squashed into one K1 commit, part 3's docstrings may describe
     a fit as the slice leaves it, and record the exception.

   I recommend the first: one sentence, and it is true.
3. **Minor: "The kind is in the name" is stated as a rule of the module** (after-lines 470-476: "of a function whose
   computation, or the check of its arguments, depends on it"). The next paragraph then lists functions that still
   take `kind` and depend on it (`derivatives_to_taylor`, `taylor_to_derivatives` until K6; the one-weight functions
   until part 5). To resolve, scope it: "The kind is in the name of the functions of the two weights: ..." or "(the
   others still take ``kind``, below)".
4. **Minor: `derivative_block_weight_to_taylor`'s refusal of a weight of the type of `z` is a shape check, and sizes
   can coincide.** The docstring shows `F + (1,)` refused and says "a weight of the type of ``z``, with sample or edge
   axes, is not a block weight". An apply weight `F + W` with `W = n + 1` at one jet variable is rank `m + 1` with
   trailing axes `F`. It is accepted as a probe table, and the `k!` lands on the sample axis. That is the price of the
   kind-free function (plan §12.2), so not a design finding. But the text should not promise the refusal. To resolve:
   "is refused by its rank or its trailing axes (where its sizes coincide with ``(d,) + F`` it cannot be told apart:
   pass block weights only)".
5. **Minor: `tests/test_jets.py:936` (`TestFrontendReach`) is missing from §2.8.** It lists `jet_to_dual_jet` and
   `dual_jet_to_jet` among the names `t3toolbox.fitting` must not re-export. After part 3 it stays green but tests a
   name that no longer exists, and nothing pins that the four new converters stay out of the frontend (the rule its
   docstring states: "neither are the dual-jet converters"). To resolve: add it to §2.8's `test_jets.py` item, the
   four converters in the old pair's place.
6. **Minor, for the orchestrator: §2.0 and ruling 50 disagree on `_weighted_sum`.** §2.0 ends: "`_weighted_sum`'s
   'the library's one place for it' ... becomes true with this, and needs no edit". Ruling 50 carries "`_weighted_sum`'s
   'the library's one place' (to point at `_metric`)" into part 3's build as an edit. With `_metric`'s new sentence
   naming the reference as the exception, the pointer is true enough as it stands. Either is fine; the build should
   do the one the record says. My suggestion: no edit, and ruling 50's item noted as settled by §2.0.

7. **Minor: §2.9 should name the backend rule of the converters and `prepare_*`.** It commits the metrics to "`xnp`
   read over `(r, block_weight, full_weight, minibatch_scale)`". The converters' texts ("the dtype is
   `probe_data_metric`'s", which includes "on jax if any input is") and `prepare_*`'s ("on jax if any array given is a
   jax array") need the same, for the jet and both weights, and for `y`, `validation` and the block weight. That
   includes a jax block weight beside numpy data: today's `prepare_derivative_data` reads mode 0 of `y`. To resolve:
   one line in §2.9, and a `test_dispatch` row each (§2.8 already adds rows; say that they include a jax weight with
   numpy data).

No finding on the signatures, the checks, the forms, the dtype rule, P3-1's routing, the examples' arithmetic, the
before-texts or the carried notes for parts 4 and 5.

## 8. What I ran

- `k1/reviewer_tools/part3_math.py` (new): 35 checks, 0 failed (§1).
- Scripts comparing the before-texts and the unchanged lines with `git show a6167bdb:...` (§4).
- Greps for the removed pair and `_omega_squared` (§6).
- `k1/reviewer_tools/part3_check_data_scan.py` (new) over 21 test files on an archive of `a6167bdb`, `-n 2` (§6).

Nothing in the repository was written but this file, the two tools and my section of `K_REVIEWER_CARRYOVER.md`.
