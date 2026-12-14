NOT YET: one should-fix finding (the block weight is unchecked on the oracle's sums-only path), five minor

# K1 part 4's prose, review round 1

Reviewer 8 (Claude), 2026-12-01. Read: `k1/prose_edits.md` §8 whole, `K1_part4_PROSE_NOTE.md`, rulings 57 to 59, the
design note §4.6 to §4.10, the plan §2.4 and §4.4, `k1/part3_pages_by_page.txt`; against the working tree (part 3 built)
and part 3's `jets.py` before its fixes (`scratchpad/implementer6/jets_before_fix.py`, over a `git archive` of `HEAD`,
for my scripts: `scratchpad/reviewer8/tree3/`). No test run.

## 1. My own mathematics (`scratchpad/reviewer8/part4_math.py`: 53 checks, 0 failed)

Loops over `np.ndindex` against vectorized forms I wrote from the texts (not the implementer's prototype), with
coinciding sizes (`d = F = W = C = 2`) and random tables:
- **The two data sums over `z`'s shape**, `y`'s `C` of 1 and the full weight's `W` and `C` of 1: ragged, then packed
  with `inf`, `nan` and `1e300` in the padding of `y` and the full weight, masked by selection (both), one product and
  one reduction. The packed sums are finite, their padding zero, and equal to the loops. Apply too. Summed over `y`'s
  own shape the sums are `|C|` times too small (the trap the broadcast avoids).
- **`take` with `W = (3, 4)`** (today's `_take_W`, which part 4 keeps): a full weight with `W` axes `(3, 1)` and `(1, 4)`
  is broadcast and gathered at the flat samples; `(1, 1)` keeps one axis of 1.
- **The old `omega` as a block weight:** `data_metric(r, blocks_to_weight(b), gamma)` against
  `probe_data_metric(order, r, b, None, gamma)` (and apply, entries) at `()`, `(2,)` with `d = n + 1`, `(1, 1)`, two
  scales: **bitwise**.
- **The `k!`:** `prepare_derivative_data(..., blocks_to_weight(w))` against `prepare_{probe,apply}_derivative_data(...,
  w)` at `(2,)`, `(1, 2)`, `(0,)`: the data bitwise, the old placed weight exactly the new block weight placed, the
  objective on derivatives reproduced; with no weight the `k!` table equal.

Every formula of §8 that I checked holds.

## 2. Findings

1. **Should fix (for the orchestrator: it extends ruling 58). The oracle's sums-only path reads the block weight
   unchecked.** §8.1.8's helper checks `y` and the full weight before it broadcasts (P4-3), and computes the terms
   by `jets._metric`, which checks nothing. On a query for `y_block_sumsq` alone the engine is not called, so nothing
   checks the block weight there. `_metric` reshapes the block weight onto the leading axes, so a block weight of
   the wrong shape is broadcast silently. Shown by `scratchpad/reviewer8/block_gap.py` on part 3's tree: a per-slot
   table `(n+1,)` given to a probe batch with `d = n + 1` is read per mode (E3b, the coincidence the split of the
   metric was made for), ragged and packed; `probe_data_metric` refuses the same input.
   - The path is a real one: the display asks for `('y_block_sumsq',)` alone, on the batch and on the validation batch
     (`optimizer_display.py:640`, `:643`).
   - P4-3's reason ("a checker no looser than the engine where the object is read without the engine") applies
     word for word to the block weight.
   - **To resolve:** the helper also checks the block weight exactly, by `jets._read_block_weight` (static, free under
     `jit`). Its docstring and §8.11 (c) should say so.
   - The class docstring's last sentence ("the oracle's own sums of the data, check the rule of ``y`` and the weights")
     is then true; today's draft of the helper makes it false for the block weight.
2. **Minor. §8.11 (c) does not say how the helper checks, or in which order.**
   - The rule exists twice already: the engine's `_check_y` / `_check_full_weight` (on a `_Setting`), and `jets`'
     `_check_of_type_of_z`, which §8.4.5 gives `size_one`.
   - A third copy in `backend/fitting.py` would be one rule in three places. Name the reader the build reuses.
   - State the order: check, then pack a ragged object (so a ragged object's edges are checked against `N_i`, as the
     engine has done since ruling 43), then mask, then multiply.
3. **Minor. §8.11 (b) misses some test sites, and says one file needs no change when it does.** My `ast` scan of
   `tests/` (calls with the keyword `weight`, `LeastSquaresBatch(`, `replace(`, the three subclasses), plus a grep for
   `'weight'` as a string:
   - **Batch constructions with `weight=`:** the list is complete.
   - **Harness calls with `weight=`**, which D5 renames, so each call site changes. 22 calls in 7 files:
     - `test_curvature.py` (6) and `test_uniform_curvature.py` (4): (b) lists both ("harness keywords");
     - `test_optimizers.py:330`, `:356`, `:802`, `:1753`, `:1777`: not listed;
     - `test_uniform_fitting.py:209`: not listed;
     - `test_dispatch.py:1472`, `:1510`, `:1708`, `:1899`: not listed;
     - **`test_zero_reference.py:415`** (`F.derivative_fit(..., weight=omega)`, in two red nodes): (b) says the file
       has "no construction with a weight" and changes "only if the run says so". It must change.
   - **Fields read by name:**
     - `test_block_sums.py:185` (`with_garbage`, `getattr(pb, 'weight')`): an `AttributeError` once the field goes,
       in green nodes. A grep for `.weight` misses it.
     - `test_oracle_data_space.py:305`, inside `TestPacking`, which is rewritten anyway.
   - **A stale docstring:** `test_data_metric.py`'s module docstring, item 5 (`:24`, "``data_metric(r, batch.weight,
     batch.minibatch_scale)``"), with `TestBatchMethod`.

   None of these would stay red if the build followed (a)'s rule "the calling tests change by the keyword only", but
   the list is meant to be complete and says otherwise for `test_zero_reference.py`.
4. **Minor. One After line is 152 columns** (`prose_edits.md:2953`, in `_y_metric_y_terms`' docstring: "...its padding
   zero. Apply and entries: one array, as on both layouts. The block weight"). The note says every After line is
   within 120 but two kept ones; my scan of §8's blocks finds this one besides.
5. **Minor (style). Two splits leave an orphan short line mid-paragraph** so as not to re-flow the next line:
   - §8.5.2's `optimizers.py:1863`, "queried here at the model's" alone on a line;
   - §8.7's `newton_cg` docstring, "``batch``'s, or the training and validation cells" then "are different quantities".

   Re-filling to the paragraph's end (as §8.6 does) reads better and is allowed: these are changed lines.
6. **Minor. `_old_fit`'s new docstring (§8.7) does not say what a derivative kind's block weight is with no
   weight.** The code bullets say the `k!` table (D12: every derivative batch has a block weight); the docstring
   speaks only of a given weight. One clause.

## 3. What holds (checked)

- **Against the design note §4.6 to §4.10 and the plan §2.4 and §4.4:**
  - the fields, their order, the two keyword-only groups and the constructor;
  - `_BATCH_LEAVES`;
  - `data_metric` by kind;
  - `check` (`y` by `check_data`; the full weight `W` and `C` of 1 with one pattern across the modes; the block weight
    exact, a container a `TypeError`; the ranks exact, so no `K`);
  - `take` (`y` gathered; the full weight gathered or kept; the block weight passed through; M-arc 18's raise);
  - the helper replacing the four functions, masking by selection, one product and one reduction, no loop over the
    modes on the uniform layer;
  - `pack_batch` (`pack_vectors`; its three refusals before packing; the block weight not packed);
  - the deletions of `pack_data`, `_pack_data_space` and `check_weight`, with every library text that names them
    (§8.10). The grep's other hits on `check_weight` are `uniform_tucker_tensor_train._check_weights_pair`, a
    different name.
  - The note's departures from §4.6 and §4.8 (`block_weight` typed as the engine's; P4-3) are right.
- **The Before blocks:** all 27 occur verbatim in today's files (my scan). The other lines over 120 are the two kept
  ones the note names.
- **The transitional sentences of parts 0 and 3:**
  - `jets.py`'s "The batch's one weight" paragraph, with its "Until the batch takes the two weights" (§8.4.2);
  - the bridge's two comment lines (§8.1.9);
  - `data_metric`'s "passes the batch's own weight", and its doctest of `check_weight` (§8.4.4);
  - `check_data`'s pointer to `check_weight`.

  A grep of `t3toolbox/` for "one weight", "Until the batch", "part N", "bridge" and `blocks_to_weight` finds no other
  sentence that part 4 makes false. The rest of `data_metric`'s and `prepare_derivative_data`'s texts describe the
  one-weight functions, still true until part 5.
- **The replacement doctest of §8.4.4** reads the packed `r` of the example above it, `(2, 1, 4)`, and the
  mode-axis-1 `wrong`, which `probe_data_metric` refuses. Right.
- **The batch's data-metric example:** `[4, 16, 36]` and `[1, 4, 9]` by hand. `check`'s examples: the full weight
  `(1, 2)` passes, a `(10,)` block weight is refused, by `_read_block_weight`'s message form.
- **`inf` in the padding:** the texts promise selection only in the oracle's two sums, and say that what the engine
  computes is masked by a product. `pack_vectors`' "must stay FINITE" is kept. They promise no more than the code
  will do; `f_resolution`'s `f` part can still be `nan` (not claimed otherwise).
- **The translation (§8.7, plan §4.4's K1 rows):**
  - plain probe: `(d,)` from `wm[:d, 0]`;
  - derivative kinds: `(d, n+1)` or `(n+1,)`, then `prepare_{probe,apply}_derivative_data`, which multiplies by `k!`
    (bitwise to today's placed weight, my check 4);
  - `(0,)` at order 0; entries derivatives through the apply kind.
  - **P4-5 is right, and more than a convenience.** On today's tree an old probe dataset given packed for a stacked
    point goes through `_shared_by_the_stack`, which iterates the packed array mode by mode, so its arrays keep the
    padded edge `N`, not `N_i`, and the engine would refuse them. Unpacking first fixes that.
  - P4-5 is complete: the validation data and an old draw's data go through the same `_old_fit`; a packed sample is
    kept and `pack_batch` compares only ragged members.
- **§8.11 (a):** every cause of `k1/part2_EXPECTED_RED.txt` and of the outside-suite record (with
  `docs/numerical_contracts.md:98`, page by page) is removed by a change of part 4. Where a test passed a form that is
  refused for good (`[3]`, `[4]`), it keeps its assertions on written-out data with the same values and gains a refusal
  test of each old form. It is then testing the same sums against the same dense oracle, the "shared" property now
  carried by `C` only. My counterexample search:
  - every harness weight is a block today (the harness places it with `blocks_to_weight`), so none becomes a refused
    full weight;
  - no other green test asks for `y_block_sumsq` alone with a shared `y` (a grep for `('y_block_sumsq',)`:
    `test_block_sums`' two, which (a) names, and the display's, whose tests build `y` exactly);
  - the sweeps use the old call form (the translation).

  I found nothing that would stay red, beyond the list gaps of finding 3.

## 4. Not done in this round

The rest of the page texts beyond the two doctests (P19's), and the battery's part-4 rows (the build's). Part 3's
fixes are now mine to review (the orchestrator's message); this review continues after it if a round 2 is needed.
