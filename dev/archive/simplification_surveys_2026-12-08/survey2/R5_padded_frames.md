# R5: can a mathematician follow the padded and aligned frames?

Scope: `t3toolbox/backend/algebra/padded_frames.py` (857 lines, 4 public functions, 28 private helpers) and
`t3toolbox/backend/algebra/uniform_padded_frames.py` (1,030 lines, 5 public, 35 private), with the linalg primitives
they stand on. The mathematics: `docs/padded_frame_cone.tex` (§4 the loop, §6 one step on cores with Algorithm 1,
§7 the start, §8 the schedule), `docs/aligned_padded_frame.md`, `docs/contributor/padded_frame_internals.md`. All
line numbers are on branch `graded-messages` as of 2026-12-08. Read-only; one numpy snippet was run (marked "ran").
Paths below are relative to `t3toolbox/backend/algebra/` unless given in full.

Terms used here, as the docs use them. A **store** is one of the frame's four families of cores: down (Tucker
factors), up, left, right. Each store's rank slots split into the **old block** (the old frame's slots, pinned) and
the **completion** (the new slots). A **directed edge** `a → b` of the T3 tree has one store's core; **its content**
`Y` is the hint's normal part seen through that edge. **Transported** means a store not in `update`: it is
re-expressed in its neighbours' new coordinates but not re-aligned. The **block layout** (uniform only): each rank
slot is `[old block | completion]`, each padded to one width with its own mask; `(Na, Rb)` is the old block's static
Tucker and bond width.

## Summary for Nick

- The **ragged** files are followable. The arithmetic of one pass already lives in 8 per-edge functions that the math
  note names one by one (Algorithm 1). What makes the pass hard is the **call sites**. Each edge function receives a
  positional tuple of 6 to 13 arrays, and the caller builds each element 20 lines away, as a sliced
  comprehension over the cores. The ragged `xmap` and `xscan` are plain Python loops
  (`base/common.py:144-186`, `:221-253`; chosen at `:337-338` of `get_backend`), so this packing buys nothing in the ragged layer. It exists so the uniform
  layer can reuse the bodies as `lax.scan` bodies.
- The **uniform** file does the same mathematics a second time. Six of its helpers are bitwise copies of ragged
  ones, because `contract`'s group `C` already absorbs the leading `d` (ran: `_new_coordinates_d`, `_u_content_d`,
  `_u_up_messages`, `_u_down_messages`, `_u_edge_d` (a copy of `_u_edge`), `_pad_trailing` (a copy of `_embed`)). Two
  more (`_u_left_edge`, `_u_right_edge`) differ from the ragged edge steps in one call.
- The uniform **loop** spreads the schedule (Algorithm 3 of the note, 10 lines) over 11 helpers and three positional
  "statics" tuples. The instrumentation clock is threaded through six of them unchanged.
- The uniform **start** spends about 40 of its 91 lines reproducing the ragged layer's Gaussian draw row for row, at
  the real rows of each stack element: a host loop per core and per element (`_store_seeds`, `ufv_padded_frame:228-237`).
  That reproduction is bitwise matching. Its one observer is a test (`tests/backend/test_uniform_padded_frame.py:282`).
- Helper counts, 63 in all: **M 23, F 7, P 21, V 6, D 6, X 0** (section 2).

---------------------------------------------------------------------------------------------------------------

## 1. Operations

Openings count the other library functions a reader must open to see what is computed, with `contract`,
`get_backend`, `tree_contains_jax` and numpy left out. "Math openings" leaves out validation as well.

| Operation | Mathematics | Entry | Openings (math only), depth | Verdict |
|---|---|---|---|---|
| Frame of the zero tensor | the orthogonal representation's layout at Tucker ranks 0, TT ranks `(1,0,…,0,1)` | `fv_empty_frame` padded_frames.py:224; `ufv_empty_frame` uniform:133 | 2, depth 1 | reads as the mathematics |
| (a) Padded frame, ragged | per store and core: `[Ā \| QR-complete(Ā, seeds)]`; carriers `left[d-1]`, `right[0]` embedded | `fv_padded_frame` :286 | 13 (6), depth 3 (`→ _padded_core → pinned_completion → _check_pinned_operands`) | reads as the mathematics: body :317-326 is one line per store, after 23 lines of checks |
| (a) Padded frame, uniform | the same, in block layout, masked | `ufv_padded_frame` uniform:172 | 13 (7), depth 3 | hard to follow: 91 lines, 40 of them placing the ragged seeds at the real rows per element |
| (b) One alignment pass, ragged | stage 1: on every directed edge `(Φ, Ξ) = ` far side through the old completion; stage 2, in message order: `Y = [g_old Φ_P + g_new \| g_old Ξ]`, `P⁺ = lead_k((I−ĀĀᵀ)Y)` completed against `Ā`, `o = P⁺ᵀ g_old`, `Ψ = [Ā\|P⁺]ᵀ g_new` | `tv_align_padded_frame` :591 | 25 (18), depth 5 (`→ _left_edge_step → _edge → pinned_leading_columns → pinned_completion → _check_pinned_operands`) | followable with effort: the per-edge bodies are the note's formulas; the call sites pack 6–13 positional arrays |
| (b) One alignment pass, uniform | the same on padded supercores; each edge one pad-safe SVD | `utv_align_padded_frame` uniform:615 → `_utv_align_kernel` :521 | 35 (≈20), depth 7 (`→ _utv_align_kernel → _sweep → _u_left_edge_step → _u_left_edge → _u_edge → _pad_safe_basis → linalg.pad_safe_svd`) | hard to follow: 78 lines of host checks and preparation, then a kernel that unpacks a 6-tuple of 4-tuples in another store order; five d-batched copies |
| (c) The schedule, ragged | `n_over` passes at working ranks; one truncating pass; then `('D','L')`,`('U','R')` pairs until both movements `< tol` or the cap; an odd remainder gets one `('D','L')` | `fv_aligned_padded_frame` :758 → `_fv_aligned_padded_frame` :784 | ≈14 beyond the step, depth 5 (csv) | reads as the mathematics: :837-856 is the note's Algorithm 3 almost line for line |
| (c) The schedule, uniform | the same, under one `jax.jit` with `fori_loop`/`while_loop`/`cond` | `ufv_aligned_padded_frame` uniform:930 → `_ufv_aligned_padded_frame` :957 → `_ufv_aligned_loop_kernel` :878 | 54 reached, 33 private, depth 9 (`entry_fragmentation.csv`) | hard to follow: the schedule is spread over `_oversampled_body`, `_pairs_cond`, `_pairs_body`, `_final_pass`, `_no_pass`, `_single_cond`, `_single_body`, `_fori`, `_cond`, `_record`, with statics in a 9-tuple |
| Compaction (uniform only) | gather each store's real slots first at the level's widths; prefix masks | `ufv_compact_frame` uniform:720 | 5, depth 2 | followable with effort: a gather; the lambdas `a3, b3, c3` (:741) must be decoded |
| Centers of a padded frame | the old centers zero-padded on every rank axis | `_fv_padded_centers` :262 | 2, depth 1 | reads as the mathematics |

The static measurement in `entry_fragmentation.csv` undercounts the ragged pass: it gives `tv_align_padded_frame`
depth 2, because the eight edge bodies are passed to `xmap` and `xscan` as values, not called. The counts above
are by hand.

---------------------------------------------------------------------------------------------------------------

## 2. Helpers

Class (test 3): **M** a named mathematical sub-step, **F** a fragment of its caller, **P** plumbing, **V** validation,
**I** instrumentation, **D** duplicate, **X** dead. Name (test 4): **yes** if a mathematician who knows the algorithm
would guess it, **part** if only with the note open, **no** if it names an implementation role or misleads.

### padded_frames.py (28)

| Helper | Line | Lines | Callers | What it does | Class | Name |
|---|---|---|---|---|---|---|
| `_update_stores` | 59 | 14 | 2 | validates `update` and puts its letters in D,U,L,R order (a jit static), with a message for the 2026.4.0 letter scheme | V | no: it updates nothing |
| `_frame_core_shapes` | 75 | 21 | 3 | the four stores' core shapes from store widths | P | yes |
| `_frame_stores` | 98 | 29 | 3 | reads a frame's store widths from its down and left widths and checks every core's shape | V | part: returns widths, not stores |
| `_rank_stores` | 129 | 17 | 3 | store widths at given ranks; checks boundary TT ranks are 1 | V | part |
| `_require_contains` | 148 | 10 | 2 | target stores ≥ old stores | V | yes |
| `_seed_rows` | 163 | 10 | 4 | rows `w..w+k-1` of `RandomState([seed, tag, key])` | M | yes |
| `_embed` | 175 | 7 | 4 | an array in the leading slots of a larger zero array | P | yes |
| `_padded_core` | 184 | 22 | 1 | one up/left/right core of the start: old core embedded, output slot completed by `pinned_completion` | M | yes |
| `_padded_tucker_factor` | 208 | 14 | 1 | one Tucker factor of the start | M | yes |
| `_fv_padded_centers` | 262 | 22 | 1 (geometry) | old centers zero-padded | M | yes |
| `_unfold` | 335 | 9 | 11 | a core matricized with one slot as columns | P | yes |
| `_fold` | 346 | 9 | 6 | its inverse | P | yes |
| `_root` | 357 | 7 | 6 | `Ξ` with `ΞΞᵀ = MᵀM`, from a thin SVD | M | part: "Gram root" would say it |
| `_new_coordinates` | 366 | 15 | 5 | one slot's completion block multiplied by `o = P⁺ᵀP` | M | yes, with the note |
| `_edge_content` | 383 | 13 | 6 | `Y = [g_old Φ_P + g_new \| g_old Ξ]`, members side by side | M | yes |
| `_edge` | 398 | 16 | 4 | `P⁺`, `o`, movement of one edge | M | part: "edge" names the place, not the result |
| `_up_message` | 416 | 10 | map body | `(Φ, Ξ)` on `c_i → l_i` | M | yes |
| `_left_message_step` | 428 | 21 | scan body (also uniform) | `(Φ, Ξ)` on `c_(j-1) → c_j` | M | yes |
| `_right_message_step` | 451 | 21 | scan body (also uniform) | `(Φ, Ξ)` on `c_(j+1) → c_j` | M | yes |
| `_down_message` | 474 | 18 | map body | `(Φ, Ξ)` on `l_i → c_i` | M | yes |
| `_down_edge` | 494 | 17 | map body | new Tucker completion of one sharing group | M | yes |
| `_left_edge_step` | 513 | 25 | scan body | new left core on `c_i → c_(i+1)` | M | yes |
| `_right_edge_step` | 540 | 26 | scan body | new right core on `c_i → c_(i-1)` | M | yes |
| `_up_edge` | 568 | 21 | map body | new up core on `c_i → l_i` | M | yes |
| `_jitted` | 712 | 7 | 2 | memoized `jax.jit` | P | yes |
| `_aligning_pass` | 724 | 25 | 1 | `step(frame, project(frame, hint))`, plus the optional clock | F + I | yes |
| `_peak` | 751 | 5 | 1 | the largest movement over passes and stack | F | no: it is the stop test's quantity |
| `_fv_aligned_padded_frame` | 784 | 74 | 2 | the schedule (and the timing twin of the public function) | M (+V, I) | role name: private twin |

### uniform_padded_frames.py (35)

| Helper | Line | Lines | Callers | What it does | Class | Name |
|---|---|---|---|---|---|---|
| `_rank_array` | 54 | 16 | 3 | ranks per stack element: a sequence broadcast, or a `(len,)+C` array checked | V/P | part |
| `_pad_trailing` | 72 | 7 | 3 | **bitwise the same code as `_embed`** (ran) | D | yes |
| `_pad_mask` | 81 | 6 | 2 | a mask with `False` appended | P | yes |
| `_store_seeds` | 89 | 26 | 1 | the ragged seed rows placed at each core's and element's real rows (host loop per element) | P (serves cross-layer reproduction) | yes |
| `_store_completion` | 117 | 14 | 1 | `pad_safe_pinned_completion` with a zero-width guard | P | yes |
| `_new_coordinates_d` | 272 | 13 | 1 | **bitwise `_new_coordinates`** for axes −3, −1 (ran) | D | no: `_d` is a batch role |
| `_pad_safe_basis` | 287 | 16 | 2 | left singular vectors of `[Ā \| Y⊥/(4‖Y⊥‖)]` by `pad_safe_svd`: pins first, then content | M | part |
| `_u_edge` | 305 | 24 | 2 | `P⁺`, `o`, movement of one edge, pad-safe | M | part: `_u_` is a layer role |
| `_u_edge_d` | 331 | 24 | 1 | **bitwise `_u_edge`** (ran) | D | no |
| `_u_content_d` | 357 | 10 | 1 | **bitwise `_edge_content`** with one member (ran) | D | no |
| `_u_up_messages` | 369 | 10 | 1 | **bitwise `_up_message`** (ran) | D | part |
| `_u_down_messages` | 381 | 22 | 1 | **bitwise `_down_message`** (ran) | D | part |
| `_u_left_edge` | 405 | 27 | 2 | `_left_edge_step` with `_u_edge` in place of `_edge` | M (near-D) | part |
| `_u_left_edge_step` | 434 | 6 | scan body | `_u_left_edge(…, True)` | P | no |
| `_u_left_edge_transport_step` | 442 | 6 | scan body | `_u_left_edge(…, False)` | P | part |
| `_u_right_edge` | 450 | 27 | 2 | `_right_edge_step` with `_u_edge` | M (near-D) | part |
| `_u_right_edge_step` | 479 | 6 | scan body | `_u_right_edge(…, True)` | P | no |
| `_u_right_edge_transport_step` | 487 | 6 | scan body | `_u_right_edge(…, False)` | P | part |
| `_sweep` | 495 | 14 | 1 | `xscan` with reversal and a zero-length case | P | part |
| `_selection` | 511 | 8 | 1 | host one-hot picking the SVD triplets after the pins | P | no |
| `_utv_align_kernel` | 521 | 92 | 1 | the arithmetic of one pass, uniform | M (+P) | role name: "kernel" |
| `_record` | 750 | 9 | 5 | writes movement `i` into the fixed-length record | P/I | part |
| `_aligning_pass` | 761 | 21 | 5 | project, step, optional clock; unpacks a 9-tuple | F + I | yes |
| `_oversampled_body` | 784 | 9 | fori body | one oversampled pass | F | yes |
| `_pairs_cond` | 795 | 6 | while cond | not stopped and a pair fits | P | part |
| `_pairs_body` | 803 | 12 | while body | one `('D','L')`,`('U','R')` pair and its stop | F | yes |
| `_final_pass` | 817 | 8 | cond branch | the odd remainder's `('D','L')` | F | yes |
| `_no_pass` | 827 | 5 | cond branch | identity | P | yes |
| `_single_cond` | 834 | 6 | while cond | not stopped and under the cap | P | part |
| `_single_body` | 842 | 9 | while body | one all-store pass and its stop | F | part |
| `_fori` | 853 | 8 | 1 | `lax.fori_loop` or a Python loop | P | yes (sibling of `common.xwhile`) |
| `_cond` | 863 | 6 | 1 | `lax.cond` or a Python branch | P | yes (sibling of `common.xwhile`) |
| `_nested_tuple` | 871 | 5 | 1 | host int array → nested tuples (hashable static) | P | yes |
| `_ufv_aligned_loop_kernel` | 878 | 50 | 1 | the schedule, start to compaction, eager or under lax | M (+P) | role name |
| `_ufv_aligned_padded_frame` | 957 | 74 | 2 | checks, the early returns, the schedule's statics, the jit call | V + P + I | role name: private twin |

### Counts

| Class | padded_frames | uniform | Total |
|---|---|---|---|
| M | 17 | 6 | 23 |
| F (F+I counted F) | 2 | 5 | 7 |
| P | 5 | 16 | 21 |
| V | 4 | 2 | 6 |
| D | 0 | 6 | 6 |
| X | 0 | 0 | 0 |
| **all** | 28 | 35 | 63 |

The ragged file is mostly M: 17 of 28, and its edge and message bodies are the units the note itself names. The
uniform file is mostly P and D: 22 of 35. Of its 6 M, two (`_u_left_edge`, `_u_right_edge`) are near-duplicates of
ragged M. What is new mathematics there is the pad-safe edge (`_pad_safe_basis`, `_u_edge`), together with the
compaction (public).

---------------------------------------------------------------------------------------------------------------

## 3. One alignment pass, quoted end to end (ragged)

This is everything a reader opens to see one pass, in reading order. Validation helpers come first, because the
entry calls them first. The linalg primitives come last.

### 3.1 The entry

```python
# padded_frames.py:591-705 (docstrings removed; left column = file line)
 591  def tv_align_padded_frame(
 592          frame:             FrameData,                                # a padded frame: old blocks in the leading slots, stack C
 593          variations:        VariationsData,                           # a tangent vector at `frame` (gauged or not), stack C
 594          old_tucker_ranks:  typ.Sequence[int],                        # len=d, the old blocks' extents; the zero tensor: (0,)*d
 595          old_tt_ranks:      typ.Sequence[int],                        # len=d+1; the zero tensor: (1, 0, ..., 0, 1)
 596  
 597          tucker_ranks:      typ.Optional[typ.Sequence[int]] = None,   # len=d, output ranks; None = the frame's own
 598          tt_ranks:          typ.Optional[typ.Sequence[int]] = None,   # len=d+1, output ranks; None = the frame's own
 599  
 600          sharing:           typ.Optional[typ.Sequence] = None,           # len=d group labels; None = unshared
 601          update:            typ.Collection[str] = ('D', 'U', 'L', 'R'),  # store letters, any order: 'D' down, 'U' up, 'L' left, 'R' right; the rest transported
 602  ) -> typ.Tuple[
 603      FrameData,   # the frame at the output ranks: old blocks bitwise, completions aligned
 604      NDArray,     # movement, shape=C: max over directed edges of ‖g_old − P⁺P⁺ᵀ g_old‖_F
 605  ]:
 607      update = _update_stores(update)
 608      xnp, xmap, xscan = get_backend(False, tree_contains_jax((frame, variations)))
 609      D, U, L, R = (tuple(xnp.asarray(c) for c in cores) for cores in frame)
 610      V, H = (tuple(xnp.asarray(c) for c in cores) for cores in variations)
 611      nD, nU, rL, rR = _frame_stores((D, U, L, R), 'frame')
 612      d = len(D)
 613      shape = tuple(int(Di.shape[-1]) for Di in D)
 614      C = tuple(D[0].shape[:-2])
 615      want = (tuple(C + (nU[i], shape[i]) for i in range(d)), tuple(C + (rL[i], nD[i], rR[i + 1]) for i in range(d)))
 616      for name, cores, core_shapes in zip(('tucker', 'tt'), (V, H), want):
 617          if tuple(tuple(c.shape) for c in cores) != core_shapes:
 618              raise ValueError('the %s variations have shapes %r; the frame gives %r'
 619                               % (name, tuple(tuple(c.shape) for c in cores), core_shapes))
 620  
 621      nD0, nU0, rL0, rR0 = _rank_stores(shape, old_tucker_ranks, old_tt_ranks, 'old')
 622      if (tucker_ranks is None) != (tt_ranks is None):
 623          raise ValueError('give both output rank sequences (tucker_ranks, tt_ranks) or neither')
 624      out = (nD, nU, rL, rR) if tucker_ranks is None else _rank_stores(shape, tucker_ranks, tt_ranks, 'output')
 625      nD1, nU1, rL1, rR1 = out
 626      for store, letter, old, new, own in zip(_STORE_NAMES, _STORE_LETTERS, (nD0, nU0, rL0, rR0), out, (nD, nU, rL, rR)):
 627          for i, (a, b, c) in enumerate(zip(old, new, own)):
 628              if not a <= b <= c:
 629                  raise ValueError('%s store %d: old %d, output %d, frame %d; the old block must fit the output and the '
 630                                   'output the frame' % (store, i, a, b, c))
 631              if b < c and letter not in update:
 632                  raise ValueError('%s store %d is truncated (%d -> %d) but not updated: a pass may not both transport '
 633                                   'and truncate' % (store, i, c, b))
 634  
 635      groups = tuple((i,) for i in range(d)) if sharing is None else sharing_module.validate_sharing(sharing, shape)
 636      for group in groups:
 637          for which, stores in (('old', nD0), ('output', nD1), ('frame', nD)):
 638              if len({stores[i] for i in group}) != 1:
 639                  raise ValueError('sharing group %r has unequal Tucker stores %r (%s); a shared factor needs one width '
 640                                   'per group' % (group, tuple(stores[i] for i in group), which))
 641  
 642      dtype = xnp.result_type(D[0], V[0])
 643      edge_end = (xnp.zeros(C + (0, 1), dtype=dtype), xnp.zeros(C + (0, 0), dtype=dtype))   # the messages past the ends
 644      coordinates_end = (xnp.zeros(C + (0, 0), dtype=dtype), xnp.zeros(C + (1, 0), dtype=dtype))
 645  
 646      # -- step 1: far-side messages at the old frames, from the far leaves inward
 647      PhiU, XiU = xmap(_up_message, (tuple(V[i][..., nU0[i]:, :] for i in range(d)), D))
 648      js = tuple(range(d - 1, 0, -1))
 649      _, ys = xscan(_left_message_step, edge_end, (
 650          tuple(H[j][..., rL0[j]:, :, :] for j in js), tuple(U[j][..., rL0[j]:, nU0[j]:, :] for j in js),
 651          tuple(L[j][..., rL0[j]:, :, rL0[j + 1]:] for j in js), tuple(R[j] for j in js),
 652          tuple(PhiU[j] for j in js), tuple(XiU[j] for j in js)))
 653      PhiL, XiL = (tuple(m[::-1]) + (end,) for m, end in zip(ys or ((), ()), edge_end))   # index i: c_i -> c_(i+1)
 654      js = tuple(range(d - 1))
 655      _, ys = xscan(_right_message_step, edge_end, (
 656          tuple(H[j][..., rR0[j + 1]:] for j in js), tuple(U[j][..., nU0[j]:, rR0[j + 1]:] for j in js),
 657          tuple(R[j][..., rR0[j]:, :, rR0[j + 1]:] for j in js), tuple(L[j] for j in js),
 658          tuple(PhiU[j] for j in js), tuple(XiU[j] for j in js)))
 659      PhiR, XiR = ((end,) + tuple(m) for m, end in zip(ys or ((), ()), edge_end))         # index i: c_i -> c_(i-1)
 660      PhiD, XiD = xmap(_down_message, (
 661          tuple(H[i][..., nD0[i]:, :] for i in range(d)), tuple(L[i][..., nD0[i]:, rL0[i + 1]:] for i in range(d)),
 662          tuple(R[i][..., rR0[i]:, nD0[i]:, :] for i in range(d)), U, PhiL, XiL, PhiR, XiR))
 663  
 664      # -- step 2: new completions, new frames: down, the left sweep, the right sweep, up
 665      D1, oD, PsiDs, moves_D = xmap(_down_edge, (
 666          tuple(D[g[0]][..., :nD0[g[0]], :] for g in groups), tuple(D[g[0]][..., nD0[g[0]]:, :] for g in groups),
 667          tuple(tuple(V[i][..., nU0[i]:, :].swapaxes(-2, -1) for i in g) for g in groups),
 668          tuple(tuple(PhiD[i][..., nU0[i]:] for i in g) for g in groups), tuple(tuple(XiD[i] for i in g) for g in groups),
 669          tuple(nD1[g[0]] - nD0[g[0]] for g in groups), ('D' in update,) * len(groups)))
 670      group_of = tuple(next((j, g.index(i)) for j, g in enumerate(groups) if i in g) for i in range(d))
 671      oD = tuple(oD[j] for j, _ in group_of)
 672      PsiD = tuple(PsiDs[j][m] for j, m in group_of)
 673      down = tuple(D1[j] for j, _ in group_of)                                          # one array per group
 674  
 675      js = tuple(range(d - 1))
 676      _, ys = xscan(_left_edge_step, coordinates_end, (
 677          tuple(H[i][..., rR0[i + 1]:] for i in js), tuple(U[i][..., nU0[i]:, rR0[i + 1]:] for i in js),
 678          tuple(R[i][..., rR0[i]:, :, rR0[i + 1]:] for i in js), tuple(L[i][..., rL0[i + 1]:] for i in js),
 679          tuple(_embed(L[i][..., :rL0[i], :nD0[i], :rL0[i + 1]], (rL1[i], nD1[i], rL0[i + 1])) for i in js),
 680          tuple(oD[i] for i in js), tuple(PsiD[i] for i in js), tuple(PhiL[i][..., rR0[i + 1]:] for i in js),
 681          tuple(XiL[i] for i in js), tuple(rL1[i + 1] - rL0[i + 1] for i in js), ('L' in update,) * len(js)))
 682      left, oL, PsiL, moves_L = ys or ((), (), (), ())
 683      oL, PsiL = ((end,) + tuple(m) for m, end in zip((oL, PsiL), coordinates_end))         # index i: c_(i-1) -> c_i
 684  
 685      js = tuple(range(d - 1, 0, -1))
 686      _, ys = xscan(_right_edge_step, coordinates_end, (
 687          tuple(H[i][..., rL0[i]:, :, :] for i in js), tuple(U[i][..., rL0[i]:, nU0[i]:, :] for i in js),
 688          tuple(L[i][..., rL0[i]:, :, rL0[i + 1]:] for i in js), tuple(R[i][..., rR0[i]:, :, :] for i in js),
 689          tuple(_embed(R[i][..., :rR0[i], :nD0[i], :rR0[i + 1]], (rR0[i], nD1[i], rR1[i + 1])) for i in js),
 690          tuple(oD[i] for i in js), tuple(PsiD[i] for i in js), tuple(PhiR[i][..., rL0[i]:] for i in js),
 691          tuple(XiR[i] for i in js), tuple(rR1[i] - rR0[i] for i in js), ('R' in update,) * len(js)))
 692      right, oR, PsiR, moves_R = (tuple(m[::-1]) for m in (ys or ((), (), (), ())))
 693      oR, PsiR = (tuple(m) + (end,) for m, end in zip((oR, PsiR), coordinates_end))         # index i: c_(i+1) -> c_i
 694  
 695      up, moves_U = xmap(_up_edge, (
 696          tuple(H[i][..., nD0[i]:, :] for i in range(d)), tuple(L[i][..., nD0[i]:, rL0[i + 1]:] for i in range(d)),
 697          tuple(R[i][..., rR0[i]:, nD0[i]:, :] for i in range(d)), tuple(U[i][..., nU0[i]:, :] for i in range(d)),
 698          tuple(_embed(U[i][..., :rL0[i], :nU0[i], :rR0[i + 1]], (rL1[i], nU0[i], rR1[i + 1])) for i in range(d)),
 699          oL, PsiL, oR, PsiR, tuple(PhiU[i][..., nD0[i]:] for i in range(d)), XiU,
 700          tuple(nU1[i] - nU0[i] for i in range(d)), ('U' in update,) * d))
 701  
 702      left = left + (_embed(L[d - 1][..., :rL0[d - 1], :nD0[d - 1], :], (rL1[d - 1], nD1[d - 1], rL1[d])),)   # carriers:
 703      right = (_embed(R[0][..., :nD0[0], :rR0[1]], (rR1[0], nD1[0], rR1[1])),) + right    # old content only
 704      movement = xnp.max(xnp.stack(tuple(moves_D) + tuple(moves_L) + tuple(moves_R) + tuple(moves_U)), axis=0)
 705      return (down, tuple(up), left, right), movement
```

Lines 607–644 (38 lines) are validation and setup. Lines 646–705 (60 lines) are the mathematics. Those 60 lines
are mostly the construction of argument tuples: each `xmap`/`xscan` call takes a tuple of 6–13 comprehensions,
each slicing one store's old block or completion off every core. Examples are :676–681 (11 comprehensions for
`_left_edge_step`) and :695–700 (13 for `_up_edge`).

### 3.2 Validation it calls

```python
# padded_frames.py:59-72 (docstrings removed; left column = file line)
  59  def _update_stores(
  60          update:  typ.Collection[str],   # single store letters, any order, e.g. ('D', 'L'): D down, U up, L left, R right
  61  ) -> typ.Tuple[str, ...]:               # the same letters in _STORE_LETTERS order: one jit static per set
  63      if (isinstance(update, str) or not update or len(set(update)) != len(update)
  64              or not set(update) <= set(_STORE_LETTERS)):
  65          message = ("update must be a non-empty tuple of the store letters 'D', 'U', 'L', 'R' without repeats "
  66                     "(D down, U up, L left, R right), e.g. ('D', 'L'); got %r" % (update,))
  67          if isinstance(update, str) or 'O' in update:      # every str is a 2026.4.0 call
  68              message += ("; that is the 2026.4.0 form, whose 'U' was the Tucker store (now 'D') and 'O' the "
  69                          "TT-shaped store (now 'U'): swap each letter and pass a tuple, e.g. 'UL' -> ('D', 'L'), "
  70                          "not ('U', 'L'), which now means up and left")
  71          raise ValueError(message)
  72      return tuple(c for c in _STORE_LETTERS if c in update)
```

```python
# padded_frames.py:75-95 (docstrings removed; left column = file line)
  75  def _frame_core_shapes(
  76          shape:        typ.Sequence[int],   # len=d, the mode sizes (N0, ..., N(d-1))
  77          down_ranks:   typ.Sequence[int],   # len=d, nD
  78          up_ranks:     typ.Sequence[int],   # len=d, nU
  79          left_ranks:   typ.Sequence[int],   # len=d+1, rL
  80          right_ranks:  typ.Sequence[int],   # len=d+1, rR
  81          stack_shape:  typ.Sequence[int],   # C
  82  ) -> typ.Tuple[
  83      typ.Tuple[typ.Tuple[int, ...], ...],   # down.  len=d, each C+(nDi, Ni)
  84      typ.Tuple[typ.Tuple[int, ...], ...],   # up.    len=d, each C+(rLi, nUi, rR(i+1))
  85      typ.Tuple[typ.Tuple[int, ...], ...],   # left.  len=d, each C+(rLi, nDi, rL(i+1))
  86      typ.Tuple[typ.Tuple[int, ...], ...],   # right. len=d, each C+(rRi, nDi, rR(i+1))
  87  ]:
  89      vs = tuple(stack_shape)
  90      d = len(shape)
  91      down = tuple(vs + (down_ranks[i], shape[i]) for i in range(d))
  92      up = tuple(vs + (left_ranks[i], up_ranks[i], right_ranks[i + 1]) for i in range(d))
  93      left = tuple(vs + (left_ranks[i], down_ranks[i], left_ranks[i + 1]) for i in range(d))
  94      right = tuple(vs + (right_ranks[i], down_ranks[i], right_ranks[i + 1]) for i in range(d))
  95      return down, up, left, right
```

```python
# padded_frames.py:98-126 (docstrings removed; left column = file line)
  98  def _frame_stores(
  99          frame:  FrameData,   # stack C
 100          name:   str,         # the argument's name, for the messages
 101  ) -> typ.Tuple[
 102      typ.Tuple[int, ...],   # nD. len=d
 103      typ.Tuple[int, ...],   # nU. len=d
 104      typ.Tuple[int, ...],   # rL. len=d+1
 105      typ.Tuple[int, ...],   # rR. len=d+1
 106  ]:
 108      down, up, left, right = frame
 109      d = len(down)
 110      if not len(up) == len(left) == len(right) == d:
 111          raise ValueError('%s: the four stores need one core per mode; got lengths %r'
 112                           % (name, tuple(len(cores) for cores in frame)))
 113      shape = tuple(int(D.shape[-1]) for D in down)
 114      stack_shape = tuple(down[0].shape[:-2])
 115      down_widths = tuple(int(D.shape[-2]) for D in down)
 116      left_widths = tuple(int(G.shape[-3]) for G in left) + (int(left[-1].shape[-1]),)
 117      stores = ranks.compute_orthogonal_representation_ranks(shape, down_widths, left_widths)
 118      expected = _frame_core_shapes(shape, *stores, stack_shape)
 119      for store, cores, core_shapes in zip(_STORE_NAMES, frame, expected):
 120          for i, (core, core_shape) in enumerate(zip(cores, core_shapes)):
 121              if tuple(core.shape) != core_shape:
 122                  raise ValueError(
 123                      '%s %s[%d] has shape %r; an orthogonal representation with down widths %r and left widths %r '
 124                      '(stack %r) has %r there' % (name, store, i, tuple(core.shape), down_widths, left_widths,
 125                                                   stack_shape, core_shape))
 126      return stores
```

```python
# padded_frames.py:129-145 (docstrings removed; left column = file line)
 129  def _rank_stores(
 130          shape:         typ.Sequence[int],   # len=d
 131          tucker_ranks:  typ.Sequence[int],   # len=d
 132          tt_ranks:      typ.Sequence[int],   # len=d+1, boundary 1
 133          which:         str,                 # 'target' | 'old' | 'output', for the message
 134  ) -> typ.Tuple[
 135      typ.Tuple[int, ...],   # nD. len=d
 136      typ.Tuple[int, ...],   # nU. len=d
 137      typ.Tuple[int, ...],   # rL. len=d+1
 138      typ.Tuple[int, ...],   # rR. len=d+1
 139  ]:
 141      stores = ranks.compute_orthogonal_representation_ranks(shape, tuple(tucker_ranks), tuple(tt_ranks))
 142      if tt_ranks[0] != 1 or tt_ranks[-1] != 1:
 143          raise ValueError('the %s boundary TT ranks are (%d, %d); a frame\'s boundary bonds are 1'
 144                           % (which, tt_ranks[0], tt_ranks[-1]))
 145      return stores
```

(`sharing_module.validate_sharing` and `ranks.compute_orthogonal_representation_ranks` are opened too.)

### 3.3 Stage 1: the far-side messages

```python
# padded_frames.py:335-363 (docstrings removed; left column = file line)
 335  def _unfold(
 336          X:     NDArray,   # C+(a, n, b)
 337          axis:  int,       # -3 | -2 | -1: the slot that becomes the columns
 338  ) -> NDArray:             # C+(rows, cols): the other two slots, row-major, as the rows
 341      xnp, _, _ = get_backend(False, tree_contains_jax(X))
 342      Y = xnp.moveaxis(X, axis, -1)
 343      return Y.reshape(Y.shape[:-3] + (Y.shape[-3] * Y.shape[-2], Y.shape[-1]))
 344  
 345  
 346  def _fold(
 347          F:            NDArray,             # C+(rows, cols): a matricization or unfolding
 348          core_widths:  typ.Sequence[int],   # len=3, the core's (a, n, b); the entry at `axis` becomes cols
 349          axis:         int,                 # -3 | -2 | -1: the slot the columns become
 350  ) -> NDArray:                              # C+(a, n, b) with cols at `axis`
 352      xnp, _, _ = get_backend(False, tree_contains_jax(F))
 353      rows = tuple(int(n) for j, n in enumerate(core_widths) if j != 3 + axis)
 354      return xnp.moveaxis(F.reshape(F.shape[:-2] + rows + (F.shape[-1],)), -1, axis)
 355  
 356  
 357  def _root(
 358          M:  NDArray,   # C+(p, q)
 359  ) -> NDArray:          # C+(q, min(p, q)): Xi with Xi Xi^T = M^T M
 361      xnp, _, _ = get_backend(False, tree_contains_jax(M))
 362      _, ss, Vh = xnp.linalg.svd(M, full_matrices=False)
 363      return Vh.swapaxes(-2, -1) * ss[..., None, :]
```

```python
# padded_frames.py:416-491 (docstrings removed; left column = file line)
 416  def _up_message(
 417          x: typ.Tuple[NDArray, NDArray],   # (VP, D): C+(kUi, Ni), the variation's completion rows ; C+(nDi, Ni)
 418  ) -> typ.Tuple[
 419      NDArray,   # PhiU. C+(kU, nD)
 420      NDArray,   # XiU.  C+(kU, z)
 421  ]:
 423      VP, D = x
 424      PhiU = contractions.contract('Ckn,Cun->Cku', VP, D)
 425      return PhiU, _root(VP.swapaxes(-2, -1) - contractions.contract('Cun,Cku->Cnk', D, PhiU))
 426  
 427  
 428  def _left_message_step(
 429          carry:  typ.Tuple[NDArray, NDArray],   # (PhiL, XiL), edge c_j -> c_(j+1): C+(kL(j+1), rR(j+1)) ; C+(kL(j+1), z)
 430          x:      typ.Tuple[NDArray, ...],       # (H_P, bU, bL, R, PhiU, XiU) at core j: C+(kLj, nDj, rR(j+1)) ;
 431                                                 #   C+(kLj, kUj, rR(j+1)); C+(kLj, nDj, kL(j+1)); C+(rRj, nDj, rR(j+1)) ;
 432                                                 #   C+(kUj, nDj) ; C+(kUj, z)
 433  ) -> typ.Tuple[
 434      typ.Tuple[NDArray, NDArray],               # (PhiL, XiL) of the edge c_(j-1) -> c_j
 435      typ.Tuple[NDArray, NDArray],               # the same, collected
 436  ]:
 438      xnp, _, _ = get_backend(False, tree_contains_jax((carry, x)))
 439      PhiL, XiL = carry
 440      H_P, bU, bL, R, PhiU, XiU = x
 441      Vb = (H_P + contractions.contract('Cxkb,Ckn->Cxnb', bU, PhiU)
 442            + contractions.contract('Cxnk,Ckb->Cxnb', bL, PhiL))
 443      rows = [_unfold(contractions.contract('Cxkb,Ckz->Cxzb', bU, XiU), -3),
 444              _unfold(contractions.contract('Cxnk,Ckz->Cxnz', bL, XiL), -3)]
 445      PhiL_next = contractions.contract('Cxnb,Canb->Cxa', Vb, R)
 446      W = _unfold(Vb - contractions.contract('Cxa,Canb->Cxnb', PhiL_next, R), -3)
 447      out = (PhiL_next, _root(xnp.concatenate([W] + rows, axis=-2)))
 448      return out, out
 449  
 450  
 451  def _right_message_step(
 452          carry:  typ.Tuple[NDArray, NDArray],   # (PhiR, XiR) of the edge c_j -> c_(j-1): C+(kRj, rLj) ; C+(kRj, z)
 453          x:      typ.Tuple[NDArray, ...],       # (H_P, bU, bR, L, PhiU, XiU) at core j: C+(rLj, nDj, kR(j+1)) ;
 454                                                 #   C+(rLj, kUj, kR(j+1)); C+(kRj, nDj, kR(j+1)); C+(rLj, nDj, rL(j+1)) ;
 455                                                 #   C+(kUj, nDj) ; C+(kUj, z)
 456  ) -> typ.Tuple[
 457      typ.Tuple[NDArray, NDArray],               # (PhiR, XiR) of the edge c_(j+1) -> c_j
 458      typ.Tuple[NDArray, NDArray],               # the same, collected
 459  ]:
 461      xnp, _, _ = get_backend(False, tree_contains_jax((carry, x)))
 462      PhiR, XiR = carry
 463      H_P, bU, bR, L, PhiU, XiU = x
 464      Vb = (H_P + contractions.contract('Cakx,Ckn->Canx', bU, PhiU)
 465            + contractions.contract('Cknx,Cka->Canx', bR, PhiR))
 466      rows = [_unfold(contractions.contract('Cakx,Ckz->Cazx', bU, XiU), -1),
 467              _unfold(contractions.contract('Cknx,Ckz->Cznx', bR, XiR), -1)]
 468      PhiR_next = contractions.contract('Canx,Canb->Cxb', Vb, L)
 469      W = _unfold(Vb - contractions.contract('Cxb,Canb->Canx', PhiR_next, L), -1)
 470      out = (PhiR_next, _root(xnp.concatenate([W] + rows, axis=-2)))
 471      return out, out
 472  
 473  
 474  def _down_message(
 475          x: typ.Tuple[NDArray, ...],   # (H_P, bL, bR, U, PhiL, XiL, PhiR, XiR) at core i: C+(rLi, kDi, rR(i+1)) ;
 476                                        #   C+(rLi, kDi, kL(i+1)) ; C+(kRi, kDi, rR(i+1)) ; C+(rLi, nUi, rR(i+1)) ;
 477                                        #   C+(kL(i+1), rR(i+1)) ; C+(kL(i+1), z) ; C+(kRi, rLi) ; C+(kRi, z)
 478  ) -> typ.Tuple[
 479      NDArray,   # PhiD. C+(kD, nU)
 480      NDArray,   # XiD.  C+(kD, z)
 481  ]:
 483      xnp, _, _ = get_backend(False, tree_contains_jax(x))
 484      H_P, bL, bR, U, PhiL, XiL, PhiR, XiR = x
 485      Vb = (H_P + contractions.contract('Caxk,Ckb->Caxb', bL, PhiL)
 486            + contractions.contract('Ckxb,Cka->Caxb', bR, PhiR))
 487      rows = [_unfold(contractions.contract('Caxk,Ckz->Caxz', bL, XiL), -2),
 488              _unfold(contractions.contract('Ckxb,Ckz->Czxb', bR, XiR), -2)]
 489      PhiD = contractions.contract('Caxb,Caub->Cxu', Vb, U)
 490      W = _unfold(Vb - contractions.contract('Cxu,Caub->Caxb', PhiD, U), -2)
 491      return PhiD, _root(xnp.concatenate([W] + rows, axis=-2))
```

### 3.4 Stage 2: the new completions

```python
# padded_frames.py:366-413 (docstrings removed; left column = file line)
 366  def _new_coordinates(
 367          X:     NDArray,   # C+(a, n, b): a core in its old slot coordinates
 368          o:     NDArray,   # C+(k1, k): P+^T P of the frame indexing slot `axis`
 369          axis:  int,       # -3 | -2 | -1
 370  ) -> NDArray:             # C+(a', n', b'): slot `axis` in the new coordinates, width X's - k + k1
 372      xnp, _, _ = get_backend(False, tree_contains_jax((X, o)))
 373      r = X.shape[axis] - o.shape[-1]
 374      if axis == -3:
 375          head, tail = X[..., :r, :, :], contractions.contract('Cxa,Canb->Cxnb', o, X[..., r:, :, :])
 376      elif axis == -2:
 377          head, tail = X[..., :r, :], contractions.contract('Cxn,Canb->Caxb', o, X[..., r:, :])
 378      else:
 379          head, tail = X[..., :r], contractions.contract('Cxb,Canb->Canx', o, X[..., r:])
 380      return xnp.concatenate([head, tail], axis=axis)
 381  
 382  
 383  def _edge_content(
 384          g_old:   NDArray,                   # C+(m, k): the old completion in the new coordinates
 385          g_news:  typ.Sequence[NDArray],     # len=members, elm_shape=C+(m, kf): near terms on the far completion
 386          PhiPs:   typ.Sequence[NDArray],     # len=members, elm_shape=C+(k, kf): the far messages, completion part
 387          Xis:     typ.Sequence[NDArray],     # len=members, elm_shape=C+(k, z): the far messages' Gram roots
 388  ) -> NDArray:                               # C+(m, sum of (kf + z)): Y, the members side by side
 390      xnp, _, _ = get_backend(False, tree_contains_jax((g_old, g_news, PhiPs, Xis)))
 391      parts = []
 392      for g_new, PhiP, Xi in zip(g_news, PhiPs, Xis):
 393          parts.append(contractions.contract('Cik,Ckb->Cib', g_old, PhiP) + g_new)
 394          parts.append(contractions.contract('Cik,Ckb->Cib', g_old, Xi))
 395      return xnp.concatenate(parts, axis=-1)
 396  
 397  
 398  def _edge(
 399          Abar:   NDArray,   # C+(m, r): the pinned old block, orthonormal columns
 400          g_old:  NDArray,   # C+(m, k): the old completion in the new coordinates
 401          Y:      NDArray,   # C+(m, q): the content (g_old itself when the store is transported)
 402          k1:     int,       # the new completion's width, r + k1 <= m
 403  ) -> typ.Tuple[
 404      NDArray,   # P+. C+(m, k1): the leading directions of (I - Abar Abar^T) Y, completed against Abar
 405      NDArray,   # o.  C+(k1, k): P+^T g_old
 406      NDArray,   # movement. shape=C: ||g_old - P+ o||_F
 407  ]:
 409      xnp, _, _ = get_backend(False, tree_contains_jax((Abar, g_old, Y)))
 410      P = linalg.pinned_leading_columns(Abar, Y, k1)
 411      o = contractions.contract('Cia,Cib->Cab', P, g_old)
 412      out = g_old - contractions.contract('Cia,Cab->Cib', P, o)
 413      return P, o, xnp.sqrt(xnp.sum(out * out, axis=(-2, -1)))
```

```python
# padded_frames.py:494-588 (docstrings removed; left column = file line)
 494  def _down_edge(
 495          x: typ.Tuple,   # (A, P_old, g_news, PhiPs, XiDs, k1, on), one sharing group: C+(s, N) ; C+(k, N) ;
 496                          #   per member C+(N, kUi) ; C+(k, kUi) ; C+(k, z) ; int ; bool (False = transport)
 497  ) -> typ.Tuple[
 498      NDArray,                  # D+.  C+(s + k1, N): the old rows, then the new completion
 499      NDArray,                  # o_D. C+(k1, k)
 500      typ.Tuple[NDArray, ...],  # PsiD per member, elm_shape=C+(s + k1, kU)
 501      NDArray,                  # movement, shape=C
 502  ]:
 504      xnp, _, _ = get_backend(False, tree_contains_jax(x[:5]))
 505      A, P_old, g_news, PhiPs, XiDs, k1, on = x
 506      g_old = P_old.swapaxes(-2, -1)
 507      Y = _edge_content(g_old, g_news, PhiPs, XiDs) if on else g_old
 508      P, o, movement = _edge(A.swapaxes(-2, -1), g_old, Y, k1)
 509      D_new = xnp.concatenate([A, P.swapaxes(-2, -1)], axis=-2)
 510      return D_new, o, tuple(contractions.contract('Cun,Cnk->Cuk', D_new, g_new) for g_new in g_news), movement
 511  
 512  
 513  def _left_edge_step(
 514          carry:  typ.Tuple[NDArray, NDArray],   # (o_L, Psi_L) of the edge c_(i-1) -> c_i: C+(k1Li, kLi) ; C+(rL1i, kRi)
 515          x:      typ.Tuple,                     # (H_P, U_P, R_P, L_P, A, o_D, PsiD, PhiP, Xi, k1, on) at core i:
 516                                                 #   C+(rLi, nDi, kR(i+1)); C+(rLi, kUi, kR(i+1)); C+(kRi, nDi, kR(i+1)) ;
 517                                                 #   C+(rLi, nDi, kL(i+1)) ; C+(rL1i, nD1i, rL0(i+1)) ; C+(k1Di, kDi) ;
 518                                                 #   C+(nD1i, kUi) ; C+(kL(i+1), kR(i+1)) ; C+(kL(i+1), z) ; int ; bool
 519  ) -> typ.Tuple[
 520      typ.Tuple[NDArray, NDArray],               # (o_L, Psi_L) of the edge c_i -> c_(i+1)
 521      typ.Tuple[NDArray, NDArray, NDArray, NDArray],   # (L+_i, o_L, Psi_L, movement)
 522  ]:
 524      xnp, _, _ = get_backend(False, tree_contains_jax((carry, x[:9])))
 525      o_L, Psi_L = carry
 526      H_P, U_P, R_P, L_P, A, o_D, PsiD, PhiP, Xi, k1, on = x
 527      M = (_new_coordinates(_new_coordinates(H_P, o_L, -3), o_D, -2)
 528           + _new_coordinates(contractions.contract('Cakx,Cnk->Canx', U_P, PsiD), o_L, -3)
 529           + _new_coordinates(contractions.contract('Cknx,Cak->Canx', R_P, Psi_L), o_D, -2))
 530      g_new = _unfold(M, -1)
 531      g_old = _unfold(_new_coordinates(_new_coordinates(L_P, o_L, -3), o_D, -2), -1)
 532      Abar = _unfold(A, -1)
 533      Y = _edge_content(g_old, (g_new,), (PhiP,), (Xi,)) if on else g_old
 534      P, o, movement = _edge(Abar, g_old, Y, k1)
 535      F = xnp.concatenate([Abar, P], axis=-1)
 536      Psi = contractions.contract('Cia,Cib->Cab', F, g_new)
 537      return (o, Psi), (_fold(F, A.shape[-3:], -1), o, Psi, movement)
 538  
 539  
 540  def _right_edge_step(
 541          carry:  typ.Tuple[NDArray, NDArray],   # (o_R, Psi_R), edge c_(i+1) -> c_i: C+(k1R(i+1), kR(i+1)) ;
 542                                                 #   C+(rR1(i+1), .)
 543          x:      typ.Tuple,                     # (H_P, U_P, L_P, R_P, A, o_D, PsiD, PhiP, Xi, k1, on) at core i:
 544                                                 #   C+(kLi, nDi, rR(i+1)); C+(kLi, kUi, rR(i+1)); C+(kLi, nDi, kL(i+1)) ;
 545                                                 #   C+(kRi, nDi, rR(i+1)) ; C+(rR0i, nD1i, rR1(i+1)) ; C+(k1Di, kDi) ;
 546                                                 #   C+(nD1i, kUi) ; C+(kRi, kLi) ; C+(kRi, z) ; int ; bool
 547  ) -> typ.Tuple[
 548      typ.Tuple[NDArray, NDArray],               # (o_R, Psi_R) of the edge c_i -> c_(i-1)
 549      typ.Tuple[NDArray, NDArray, NDArray, NDArray],   # (R+_i, o_R, Psi_R, movement)
 550  ]:
 552      xnp, _, _ = get_backend(False, tree_contains_jax((carry, x[:9])))
 553      o_R, Psi_R = carry
 554      H_P, U_P, L_P, R_P, A, o_D, PsiD, PhiP, Xi, k1, on = x
 555      M = (_new_coordinates(_new_coordinates(H_P, o_D, -2), o_R, -1)
 556           + _new_coordinates(contractions.contract('Cxkb,Cnk->Cxnb', U_P, PsiD), o_R, -1)
 557           + _new_coordinates(contractions.contract('Cxnk,Cbk->Cxnb', L_P, Psi_R), o_D, -2))
 558      g_new = _unfold(M, -3)
 559      g_old = _unfold(_new_coordinates(_new_coordinates(R_P, o_D, -2), o_R, -1), -3)
 560      Abar = _unfold(A, -3)
 561      Y = _edge_content(g_old, (g_new,), (PhiP,), (Xi,)) if on else g_old
 562      P, o, movement = _edge(Abar, g_old, Y, k1)
 563      F = xnp.concatenate([Abar, P], axis=-1)
 564      Psi = contractions.contract('Cia,Cib->Cab', F, g_new)
 565      return (o, Psi), (_fold(F, A.shape[-3:], -3), o, Psi, movement)
 566  
 567  
 568  def _up_edge(
 569          x: typ.Tuple,   # (H_P, L_P, R_P, U_P, A, o_L, Psi_L, o_R, Psi_R, PhiP, Xi, k1, on) at core i:
 570                          #   C+(rLi, kDi, rR(i+1)); C+(rLi, kDi, kL(i+1)); C+(kRi, kDi, rR(i+1)); C+(rLi, kUi, rR(i+1)) ;
 571                          #   C+(rL1i, nU0i, rR1(i+1)) ; C+(k1Li, kLi) ; C+(rL1i, kRi) ; C+(k1R(i+1), kR(i+1)) ;
 572                          #   C+(rR1(i+1), kL(i+1)) ; C+(kUi, kDi) ; C+(kUi, z) ; int ; bool
 573  ) -> typ.Tuple[
 574      NDArray,   # U+_i. C+(rL1i, nU1i, rR1(i+1))
 575      NDArray,   # movement, shape=C
 576  ]:
 578      xnp, _, _ = get_backend(False, tree_contains_jax(x[:11]))
 579      H_P, L_P, R_P, U_P, A, o_L, Psi_L, o_R, Psi_R, PhiP, Xi, k1, on = x
 580      M = (_new_coordinates(_new_coordinates(H_P, o_L, -3), o_R, -1)
 581           + _new_coordinates(contractions.contract('Caxk,Cbk->Caxb', L_P, Psi_R), o_L, -3)
 582           + _new_coordinates(contractions.contract('Ckxb,Cak->Caxb', R_P, Psi_L), o_R, -1))
 583      g_new = _unfold(M, -2)
 584      g_old = _unfold(_new_coordinates(_new_coordinates(U_P, o_L, -3), o_R, -1), -2)
 585      Abar = _unfold(A, -2)
 586      Y = _edge_content(g_old, (g_new,), (PhiP,), (Xi,)) if on else g_old
 587      P, _, movement = _edge(Abar, g_old, Y, k1)
 588      return _fold(xnp.concatenate([Abar, P], axis=-1), A.shape[-3:], -2), movement
```

```python
# padded_frames.py:175-181 (docstrings removed; left column = file line)
 175  def _embed(
 176          A:      NDArray,             # C+(a1, ..., ak)
 177          shape:  typ.Sequence[int],   # len=k, (t1, ..., tk), each t >= a
 178  ) -> NDArray:                        # C+(t1, ..., tk): A in the leading slots, zeros elsewhere
 180      nC = A.ndim - len(shape)
 181      return linalg.pad_or_truncate(A, [(0, 0)] * nC + [(0, t - a) for t, a in zip(shape, A.shape[nC:])])
```

### 3.5 The linalg it reaches

```python
# linalg.py:940-1000 (docstrings removed; left column = file line)
 940  def pinned_leading_columns(
 941          pinned:  NDArray,   # C+(n, s): orthonormal columns, held fixed
 942          A:       NDArray,   # C+(n, m): the content whose leading directions are wanted
 943          k:       int,       # s + k <= n (structural)
 944  ) -> NDArray:               # C+(n, k): the leading k left singular directions of (I - P P^T) A, completed against P
 984      use_jax = tree_contains_jax((pinned, A))
 985      xnp, _, _ = get_backend(False, use_jax)
 986  
 987      pinned = xnp.asarray(pinned)
 988      A = xnp.asarray(A)
 989      _check_pinned_operands(pinned, A, k, 'A')
 990      C = pinned.shape[:-2]
 991      n = pinned.shape[-2]
 992      if k == 0:
 993          return xnp.zeros(C + (n, 0), dtype=xnp.result_type(pinned, A))
 994      if A.shape[-1] == 0:    # no content: the completion of zero seeds
 995          return pinned_completion(pinned, A, k)
 996  
 997      PtA_Cab = contractions.contract('Cia,Cib->Cab', pinned, A)
 998      Aperp_Cib = A - contractions.contract('Cia,Cab->Cib', pinned, PtA_Cab)
 999      U_Cix, _, _ = xnp.linalg.svd(Aperp_Cib, full_matrices=False)     # C+(n, min(n, m)), descending
1000      return pinned_completion(pinned, U_Cix, k)
```

```python
# linalg.py:857-937 (docstrings removed; left column = file line)
 857  def pinned_completion(
 858          pinned:  NDArray,   # C+(n, s): orthonormal columns, held fixed (s may be 0)
 859          seeds:   NDArray,   # C+(n, m): directions to complete from, in order; m < k pads with zero columns
 860          k:       int,       # completion columns; s + k <= n (structural)
 861  ) -> NDArray:               # C+(n, k): orthonormal columns orthogonal to span(pinned); sign-fixed
 917      use_jax = tree_contains_jax((pinned, seeds))
 918      xnp, _, _ = get_backend(False, use_jax)
 919  
 920      pinned = xnp.asarray(pinned)
 921      seeds = xnp.asarray(seeds)
 922      _check_pinned_operands(pinned, seeds, k, 'seeds')
 923      C = pinned.shape[:-2]
 924      n, s = pinned.shape[-2:]
 925      m = seeds.shape[-1]
 926      dtype = xnp.result_type(pinned, seeds)
 927      if k == 0:
 928          return xnp.zeros(C + (n, 0), dtype=dtype)
 929  
 930      if m >= k:
 931          S_Cnk = seeds[..., :k]
 932      else:   # missing seeds are zero columns: Householder completes them deterministically
 933          S_Cnk = xnp.concatenate([seeds, xnp.zeros(C + (n, k - m), dtype=seeds.dtype)], axis=-1)
 934      Q_Cnx, R_Cxx = xnp.linalg.qr(xnp.concatenate([pinned, S_Cnk], axis=-1))    # reduced Householder, x = s+k
 935      diag_Ck = xnp.diagonal(R_Cxx, axis1=-2, axis2=-1)[..., s:s + k]
 936      sg_Ck = xnp.where(diag_Ck >= 0, 1.0, -1.0).astype(Q_Cnx.dtype)   # the _haar_rows sign rule (float literals:
 937      return Q_Cnx[..., :, s:s + k] * sg_Ck[..., None, :]              #   an int where would promote float32)
```

```python
# linalg.py:836-854 (docstrings removed; left column = file line)
 836  def _check_pinned_operands(
 837          pinned:  NDArray,   # C+(n, s)
 838          other:   NDArray,   # C+(n, m)
 839          k:       int,
 840          name:    str,       # the second operand's argument name, for the message
 841  ) -> None:
 843      if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 0:
 844          raise ValueError('k must be a non-negative int, got %r' % (k,))
 845      if pinned.ndim < 2 or other.ndim < 2:
 846          raise ValueError('pinned and %s must be C+(n, .) arrays; got shapes %s and %s'
 847                           % (name, pinned.shape, other.shape))
 848      if pinned.shape[:-1] != other.shape[:-1]:
 849          raise ValueError('pinned %s and %s %s must share the stack C and the row count n'
 850                           % (pinned.shape, name, other.shape))
 851      n, s = pinned.shape[-2:]
 852      if s + k > n:
 853          raise ValueError('s + k = %d + %d exceeds n = %d: no %d orthonormal columns complete %d pinned '
 854                           'ones in R^%d' % (s, k, n, k, s, n))
```

### 3.6 What makes it hard (tests 2–7)

- **Openings: 25, 18 of them mathematics; depth 5.** That is a lot for one pass. The cause is not the number of
  mathematical units: the note's Algorithm 1 names the same eight per-edge computations. The cause is how they
  are wired together.
- **Positional packing across 20 lines (tests 5, 6).** `_up_edge` (:568) unpacks
  `H_P, L_P, R_P, U_P, A, o_L, Psi_L, o_R, Psi_R, PhiP, Xi, k1, on`: 13 positions. The caller builds them at
  :695–700 as 13 comprehensions in one argument tuple. To learn what `A` is in `_up_edge`, the reader counts to the
  fifth comprehension at :698:
  `_embed(U[i][..., :rL0[i], :nU0[i], :rR0[i + 1]], (rL1[i], nU0[i], rR1[i + 1]))`. The 8-line shape comment at
  :569–572 is there to make this matching possible. In the ragged layer the packing serves nothing:
  `get_backend(False, …)` returns `ragged_map`/`ragged_scan` (`base/common.py:337-338`), which are
  Python loops over tuples (`base/common.py:174-186`). The bodies have the `(carry, x)` scan form so that the
  uniform kernel can import two of them (`_left_message_step`, `_right_message_step`, uniform:35-37) and pass them
  to `jax.lax.scan`.
- **Index bookkeeping in the caller (test 5).** Scans over `range(d-1, 0, -1)` with outputs reversed (:653, :692),
  zero-size "end" messages appended or prepended (:643–644, :653, :659, :683, :693), `ys or ((), ())` for `d = 1`
  (:653, :659, :682, :692), and the group-to-member map `group_of` (:670–673). Each line is easy. Together they
  stand between the reader and the statement "for each edge, in message order, compute `P⁺`".
- **A flag delivered as data (test 6).** `on` (store updated or transported) reaches each body as a per-core tuple
  of equal booleans, `('L' in update,) * len(js)` (:681, :669, :691, :700). Inside the body,
  `Y = _edge_content(…) if on else g_old` (:533) chooses between two computations.
- **Axis numbers in place of slot names (test 4).**
  `_new_coordinates(_new_coordinates(H_P, o_L, -3), o_D, -2)` (:527) means "re-express the left-bond slot by `o_L`
  and the Tucker slot by `o_D`". The reader has to translate `-3` and `-2` into slots. The pattern recurs 12
  times in the three edge steps.

### 3.7 Rewrite sketch: one pass, as Algorithm 1, in one place

The plan keeps every per-edge function, because each is a unit the note names. It gives them named arguments, and
it writes the pass as plain loops in the note's order, with each slice beside the name it binds. The validation
goes into one call. Behaviour, options (`tucker_ranks`, `tt_ranks`, `sharing`, `update`), carriers, zero-size end
messages and the `d = 1` case are kept. The edge bodies keep the same arithmetic; only their signatures change from
`(carry, x)` to named arguments.

```python
def tv_align_padded_frame(frame, variations, old_tucker_ranks, old_tt_ranks,
                          tucker_ranks=None, tt_ranks=None, sharing=None, update=('D', 'U', 'L', 'R')):
    """One alignment step (padded_frame_cone.tex §6, Algorithm 1)."""
    update = _update_stores(update)
    (D, U, L, R), (V, H) = frame, variations
    (nD0, nU0, rL0, rR0), (nD1, nU1, rL1, rR1), groups = _check_step(            # all of :609-640, one call
        frame, variations, old_tucker_ranks, old_tt_ranks, tucker_ranks, tt_ranks, sharing, update)
    xnp, _, _ = get_backend(False, tree_contains_jax((frame, variations)))
    d, C, dtype = len(D), tuple(D[0].shape[:-2]), xnp.result_type(D[0], V[0])
    no_message = (xnp.zeros(C + (0, 1), dtype=dtype), xnp.zeros(C + (0, 0), dtype=dtype))   # past the chain's ends
    no_map = (xnp.zeros(C + (0, 0), dtype=dtype), xnp.zeros(C + (1, 0), dtype=dtype))

    # -- Stage 1. On each directed edge, what the far side sends through the old completion: (Phi, Xi).
    PhiU, XiU = [None] * d, [None] * d                                                  # c_i -> l_i
    for i in range(d):
        PhiU[i], XiU[i] = _up_message(VP=V[i][..., nU0[i]:, :], D=D[i])
    PhiL, XiL = [None] * d, [None] * d                                                  # c_i -> c_(i+1)
    PhiL[d - 1], XiL[d - 1] = no_message
    for j in range(d - 1, 0, -1):
        PhiL[j - 1], XiL[j - 1] = _left_message(
            PhiL[j], XiL[j], H_P=H[j][..., rL0[j]:, :, :], bU=U[j][..., rL0[j]:, nU0[j]:, :],
            bL=L[j][..., rL0[j]:, :, rL0[j + 1]:], R=R[j], PhiU=PhiU[j], XiU=XiU[j])
    PhiR, XiR = [None] * d, [None] * d                                                  # c_i -> c_(i-1)
    PhiR[0], XiR[0] = no_message
    for j in range(d - 1):
        PhiR[j + 1], XiR[j + 1] = _right_message(
            PhiR[j], XiR[j], H_P=H[j][..., rR0[j + 1]:], bU=U[j][..., nU0[j]:, rR0[j + 1]:],
            bR=R[j][..., rR0[j]:, :, rR0[j + 1]:], L=L[j], PhiU=PhiU[j], XiU=XiU[j])
    PhiD, XiD = [None] * d, [None] * d                                                  # l_i -> c_i
    for i in range(d):
        PhiD[i], XiD[i] = _down_message(
            H_P=H[i][..., nD0[i]:, :], bL=L[i][..., nD0[i]:, rL0[i + 1]:], bR=R[i][..., rR0[i]:, nD0[i]:, :],
            U=U[i], PhiL=PhiL[i], XiL=XiL[i], PhiR=PhiR[i], XiR=XiR[i])

    # -- Stage 2, in message order. At each edge: P+ (new completion), o = P+^T P_old, Psi, movement.
    down, oD, PsiD, moves = [None] * d, [None] * d, [None] * d, []
    for g in groups:                                                                    # l_i -> c_i, per group
        f = g[0]
        D_g, o_g, Psi_g, move = _down_edge(
            A=D[f][..., :nD0[f], :], P_old=D[f][..., nD0[f]:, :],
            g_news=[V[i][..., nU0[i]:, :].swapaxes(-2, -1) for i in g],
            PhiPs=[PhiD[i][..., nU0[i]:] for i in g], Xis=[XiD[i] for i in g],
            k1=nD1[f] - nD0[f], updated='D' in update)
        for m, i in enumerate(g):                                                       # one factor per group
            down[i], oD[i], PsiD[i] = D_g, o_g, Psi_g[m]
        moves.append(move)

    left, oL, PsiL = [None] * d, [None] * d, [None] * d                                 # c_i -> c_(i+1)
    oL[0], PsiL[0] = no_map
    for i in range(d - 1):
        left[i], oL[i + 1], PsiL[i + 1], move = _left_edge(
            oL[i], PsiL[i],
            H_P=H[i][..., rR0[i + 1]:], U_P=U[i][..., nU0[i]:, rR0[i + 1]:],
            R_P=R[i][..., rR0[i]:, :, rR0[i + 1]:], L_P=L[i][..., rL0[i + 1]:],
            A=_embed(L[i][..., :rL0[i], :nD0[i], :rL0[i + 1]], (rL1[i], nD1[i], rL0[i + 1])),
            o_D=oD[i], PsiD=PsiD[i], PhiP=PhiL[i][..., rR0[i + 1]:], Xi=XiL[i],
            k1=rL1[i + 1] - rL0[i + 1], updated='L' in update)
        moves.append(move)

    right, oR, PsiR = [None] * d, [None] * d, [None] * d                                # c_i -> c_(i-1)
    oR[d - 1], PsiR[d - 1] = no_map
    for i in range(d - 1, 0, -1):
        right[i], oR[i - 1], PsiR[i - 1], move = _right_edge(
            oR[i], PsiR[i],
            H_P=H[i][..., rL0[i]:, :, :], U_P=U[i][..., rL0[i]:, nU0[i]:, :],
            L_P=L[i][..., rL0[i]:, :, rL0[i + 1]:], R_P=R[i][..., rR0[i]:, :, :],
            A=_embed(R[i][..., :rR0[i], :nD0[i], :rR0[i + 1]], (rR0[i], nD1[i], rR1[i + 1])),
            o_D=oD[i], PsiD=PsiD[i], PhiP=PhiR[i][..., rL0[i]:], Xi=XiR[i],
            k1=rR1[i] - rR0[i], updated='R' in update)
        moves.append(move)

    up = [None] * d                                                                     # c_i -> l_i
    for i in range(d):
        up[i], move = _up_edge(
            H_P=H[i][..., nD0[i]:, :], L_P=L[i][..., nD0[i]:, rL0[i + 1]:], R_P=R[i][..., rR0[i]:, nD0[i]:, :],
            U_P=U[i][..., nU0[i]:, :],
            A=_embed(U[i][..., :rL0[i], :nU0[i], :rR0[i + 1]], (rL1[i], nU0[i], rR1[i + 1])),
            o_L=oL[i], Psi_L=PsiL[i], o_R=oR[i], Psi_R=PsiR[i],
            PhiP=PhiU[i][..., nD0[i]:], Xi=XiU[i], k1=nU1[i] - nU0[i], updated='U' in update)
        moves.append(move)

    left[d - 1] = _embed(L[d - 1][..., :rL0[d - 1], :nD0[d - 1], :], (rL1[d - 1], nD1[d - 1], rL1[d]))  # carriers:
    right[0] = _embed(R[0][..., :nD0[0], :rR0[1]], (rR1[0], nD1[0], rR1[1]))                      # old content
    return (tuple(down), tuple(up), tuple(left), tuple(right)), xnp.max(xnp.stack(moves), axis=0)
```

The edge bodies keep their arithmetic and get named parameters, for example
`def _left_edge(o_L, Psi_L, *, H_P, U_P, R_P, L_P, A, o_D, PsiD, PhiP, Xi, k1, updated)`. A further step, smaller and
independent: give `_new_coordinates` the slot by name (`slot='left'|'tucker'|'right'`) and not by `-3/-2/-1`.

**Honest cost.**
- *Uniform sharing.* `uniform_padded_frames` passes `_left_message_step` and `_right_message_step` to
  `jax.lax.scan`, which needs the `(carry, x)` form. Two 2-line adapters in the uniform file keep that:
  `def _left_message_step(carry, x): return _left_message(*carry, **dict(zip(_LEFT_MESSAGE_INPUTS, x)))` or the
  explicit positional unpack. The positional mapping still exists, but in one place, beside the scan that needs it.
- *Compiled program.* No change. Under `use_jit` the ragged step is jitted whole (`_jitted(tv_align_padded_frame,
  …)`, :828), and `ragged_scan` already unrolls into the same per-core operations.
- *Length.* About the same as :646–705. What changes is that each slice sits next to its name.
- *Unsure.* Whether Nick prefers lists filled by index (`PhiL[j - 1] = …`) or tuples built by recursion. The lists are
  local and never escape, so the aim "mutable state is avoided" is not touched in any way a caller sees.

---------------------------------------------------------------------------------------------------------------

## 4. The uniform pass: what it adds, and how much is the same mathematics again

### 4.1 What the uniform layer genuinely adds

| Addition | Where | Mathematics or plumbing |
|---|---|---|
| Block layout `[old \| completion]` per slot, static split `(Na, Rb)`, masks per block | `ufv_padded_frame` :210-220; `utv_align_padded_frame` :686-691 | plumbing that represents "old block / completion" in fixed shapes |
| Ranks per stack element (`(d,)+C` rank arrays) | `_rank_array` :54 | a genuine generalization: elements of the stack may grow differently |
| The pad-safe edge: `pad_safe_svd` of `[Ā \| Y⊥/(4‖Y⊥‖_F)]`, pins first, then a host one-hot picks the `k⁺` triplets after the pin count | `_pad_safe_basis` :287, `_u_edge` :305, `_selection` :511 | mathematics: a second construction of "leading `k⁺` directions of `Y⊥`, completed against `Ā`" (see §6) |
| Host preparation: real-row masks, pin masks, one-hots, group tables, then `partition_static` | `utv_align_padded_frame` :686-708 | plumbing |
| The compaction to a level's widths | `ufv_compact_frame` :720 | plumbing with a mathematical purpose: Newton then reuses compiled programs |
| The whole loop as one `jax.jit`: `fori_loop`, `while_loop`, `cond`, fixed-length NaN record, hashable schedule | :750-928, :1020-1026 | plumbing |

### 4.2 The same mathematics again

Ran, numpy, `d = 3`, `C = (2,)`, random inputs. In each case the ragged helper, applied to the `(d,)+C` stacked
arrays, returned arrays `np.array_equal` to the uniform helper:

| Uniform helper | Is bitwise | Why it works |
|---|---|---|
| `_new_coordinates_d` :272 | `padded_frames._new_coordinates` :366 | `'Cxa,Canb->Cxnb'` with `C` absorbing `(d,)+C` |
| `_u_content_d` :357 | `_edge_content` :383 with one member | same |
| `_u_up_messages` :369 | `_up_message` :416 | same |
| `_u_down_messages` :381 | `_down_message` :474 | same |
| `_u_edge_d` :331 | `_u_edge` :305 (same file) | same |
| `_pad_trailing` :72 | `_embed` :175 | identical source, other name |

This confirms round 1's five and adds a sixth, `_pad_trailing`. Close to these:

- `_u_left_edge` :405 and `_u_right_edge` :450 are `_left_edge_step` :513 and `_right_edge_step` :540 line for line.
  The only difference is the edge call (`_u_edge(Abar, pins, g_old, Y, rows, sel)` against
  `_edge(Abar, g_old, Y, k1)`), plus a fold-width spelling that gives the same result (`_fold` ignores the width at
  `axis`, :353).
- The kernel's down edge (:566-580) restates `_down_edge` :494. One difference: `_u_edge_d` returns `o` and the
  movement computed on the group's first member, which the kernel discards (:573). It then recomputes them per
  member (:576-578). The two agree only while the group's factors are tied, which the frame guarantees.
- The kernel's up edge (:595-607) restates `_up_edge` :568 at `d` batch.
- `ufv_padded_frame` :172 restates `fv_padded_frame` :286, store by store (:222-261 against :317-326).
- The loop kernel's schedule (:914-925) restates `_fv_aligned_padded_frame` :837-856 in lax form.

Counting lines in the uniform file: about 140 lines of signatures and bodies (the six bitwise copies and the two
near-copies) repeat the ragged mathematics outright. About 100 more (the kernel's edges, the start's stores, the
loop) restate it in another layout, which the layout makes necessary. The rest, roughly half the file, is block
layout, masks, validation and lax control flow.

### 4.3 The uniform pass, as Nick would assemble it

`utv_align_padded_frame` :615 is 96 lines. Of these, :630-685 (56 lines) check shapes, mask counts, splits, rank
containment, the no-transport-and-truncate rule and the sharing groups. Then :686-707 build `rows`, `pins`, `sels`
and the group tables. Then `partition_static` and one kernel call. The kernel opens with:

```python
# uniform_padded_frames.py:534-550 (docstrings removed; left column = file line)
 534      (D, U, L, R), (V, H), host = rebuild_static(dynamic, skeleton)
 535      shape, masks, (rowD, rowL, rowR, rowU), (pinD, pinL, pinR, pinU), (selD, selL, selR, selU), groups = host
 536      members, valid, first, group_of = (np.asarray(t) for t in groups)
 537      xnp, _, xscan = get_backend(True, tree_contains_jax((D, U, L, R, V, H)))
 538      Na, Rb = split
 539      d = D.shape[0]
 540      C = tuple(D.shape[1:-2])
 541      nT, N = D.shape[-2:]
 542      rT = L.shape[-1]
 543      Ka, Kb = nT - Na, rT - Rb
 544      Ka1, Kb1 = selD.shape[-1], selL.shape[-1]
 545      nT1, rT1 = Na + Ka1, Rb + Kb1
 546      dtype = xnp.result_type(D, V)
 547      zeros = lambda *s: xnp.zeros(s, dtype=dtype)
 548  
 549      D, U, L, R = ufv_masking.ufv_apply_frame_masks((D, U, L, R, shape, masks))            # masked once
 550      V, H = ufv_masking.ufv_apply_variations_masks((V, H, shape, ufv_masking.ufv_variation_masks(masks)))
```

Two things make this hard to read:

- `host` is a 6-tuple whose third, fourth and fifth elements are 4-tuples **in message order `(D, L, R, U)`**
  (built at :699-706, unpacked at :535). Everywhere else the file uses the physical order `(D, U, L, R)`
  (`_STORE_LETTERS`, the frame tuple, the masks). A reader who meets `rows[1]` has to know which order applies.
- The kernel is jittable by itself, through `partition_static` (:708) and `rebuild_static` (:534). No library path
  jits it alone. The library's jit path jits the whole loop, in which `utv_align_padded_frame` is traced inline. The
  dispatch test also jits `utv_align_padded_frame` directly through a lambda
  (`tests/test_dispatch.py:3296-3298`). So the round trip through `partition_static` and `rebuild_static` adds a
  layer, and the public function already offers what it provides. Whether an outside caller jits the kernel alone:
  not determined.

### 4.4 Rewrite sketch for the uniform pass

These keep every behaviour and the compiled program (in numpy the replaced helpers give bitwise the same arrays, so
under jax they trace the same operations):

1. **Import the ragged bodies.** Delete `_new_coordinates_d`, `_u_content_d`, `_u_up_messages`, `_u_down_messages`
   and `_pad_trailing`. In the kernel:
   ```python
   PhiU, XiU = _up_message((V[..., Na:, :], D))                                                  # was _u_up_messages
   PhiD, XiD = _down_message((H[..., Na:, :], L[..., Na:, Rb:], R[..., Rb:, Na:, :], U, PhiL, XiL, PhiR, XiR))
   Y = _edge_content(g_old, (g_new,), (PhiD[..., Na:],), (XiD,)) if 'D' in update else g_old     # was _u_content_d
   M = (_new_coordinates(_new_coordinates(H[..., Na:, :], oL, -3), oR, -1) + ...)               # was _new_coordinates_d
   ```
   With the §3.7 named signatures these become keyword calls.
2. **One edge function per layer, not per batch shape.** Delete `_u_edge_d` and call `_u_edge` at both sites.
3. **The flag as a static, not four wrappers.** Today `_u_left_edge_step` and `_u_left_edge_transport_step` (and the
   right pair) exist because a `lax.scan` body must be module-level and `on` must be static. Choosing the body by
   `'L' in update` at the call site already does that. Two module-level bodies remain necessary unless the
   scan-body rule allows `functools.partial(_u_left_edge, on=...)` here, as it already does for the loop bodies
   (`_ufv_aligned_loop_kernel` docstring :893-899). That is a ruling for Nick, not a code question.
4. **Store order.** Build `rows`, `pins` and `sels` in the physical order `(D, U, L, R)`, or group them per store:
   `edge_structure = ((rowD, pinD, selD), (rowU, pinU, selU), (rowL, pinL, selL), (rowR, pinR, selR))`.
   `partition_static` walks tuples, so either works. Dicts would not (`base/common.py:750-756`).

Cost: none in the compiled program. The kernel's line count shrinks by the deleted helpers. Unsure: whether
`jax.lax.scan` traces of the imported ragged bodies differ in any way that matters from the copies. They are the
same source, so they should not.

---------------------------------------------------------------------------------------------------------------

## 5. The completion itself: which lines serve which aim

"Complete this orthonormal block with new orthonormal directions" is implemented four times:

| Where | Construction | Used by |
|---|---|---|
| `linalg.pinned_completion` linalg.py:857 | sign-fixed Householder QR of `[Ā \| seeds[:k]]`, columns `s..s+k-1` | ragged start (`_padded_core` :203, `_padded_tucker_factor` :220); ragged edge, via `pinned_leading_columns` |
| `linalg.pinned_leading_columns` linalg.py:940 | thin SVD of `Y⊥ = Y − Ā(ĀᵀY)`, then `pinned_completion(Ā, U, k)` | ragged edge (`_edge` :410) |
| `linalg.pad_safe_pinned_completion` linalg.py:1003 | the same QR on the real block of a padded matrix, through host row and column permutations | uniform start (`_store_completion` :129, Tucker at :239) |
| `_pad_safe_basis` + `_selection` uniform:287, :511 | `pad_safe_svd` of `[Ā \| Y⊥/(4‖Y⊥‖_F)]`: pins have singular value 1, content at most 1/4, so pins lead; a one-hot takes the next `k⁺` | uniform edge (`_u_edge` :322-325) |

Nick: "complete the orthonormal frame however you like". Against that, here is what the start's construction does
and which aim each part serves:

| What the code does | Lines | Serves |
|---|---|---|
| some orthonormal columns orthogonal to `Ā`, for any input, with no tolerance | `pinned_completion` :930-937; `pad_safe_pinned_completion` :1077-1091 | **the completion** (required); degenerate seeds still completed (the degenerate-point goal) |
| junk rows and columns kept out of the reflectors (real rows first, real pins first, selected seeds next) | `pad_safe_pinned_completion` :1080-1088 | **pad safety** (required in the uniform layer, whatever the seeds) |
| Gaussian seeds from `RandomState([seed, tag, key])` | `_seed_rows` :172 | **seeded reproducibility** (wanted) |
| slot `s` seeded by row `s` of its stream (rows `w..w+k-1`) | `_seed_rows` :172 (`[w:]`) | **freshness along a chain of starts**: a start of a start never reuses a seed (`tests/backend/test_uniform_padded_frame.py:257-260`, the pivot check :284). A property of the convention; isotropy depends on it only when starts are chained without a fit |
| keyed per store and per mode (sharing group's first mode) | `_SEED_TAGS` :160, `first` :318 | per-core reproducibility independent of the other cores; one draw per sharing group |
| the stream drawn at the **ragged** unfolding's row length, on the host, legacy `RandomState` | `_seed_rows` :172 (`p`) | the ragged convention's definition |
| the uniform layer placing those same rows at each core's and element's real rows, in ragged row-major order, by a host loop per element | `_store_seeds` :89-114; Tucker seeds :228-237 | **exact reproduction of the ragged draw in the uniform layer** (bitwise matching: don't-care). Its observer is `TestStartChains` (`tests/backend/test_uniform_padded_frame.py:282`, uniform start against the ragged start to 1e-12) |
| the QR, not an SVD, so that column `j` is seed `j` made orthogonal (Gram–Schmidt order) | `padded_frame_internals.md` "The start"; `pad_safe_pinned_completion` column permutation :1081-1083 | the convention's definition (order by seed, not by singular value). Partly needed for pad safety anyway (pins must lead) |

The docs already say the two layers' starts differ in practice. The ragged and uniform orthogonalizations of one
point choose different slot signs, so the starts are 0.95 to 1.00 apart in span (`docs/aligned_padded_frame.md`
"Representation dependence"). The aligned output does not depend on the start, up to `tol`. So reproducing the
ragged draw row for row in the uniform layer shows up only when both layers are handed the identical old frame,
which is what the test does.

**Sketch of a uniform start without the reproduction** (keeps reproducibility, pad safety, degenerate completion and
freshness; drops equality with the ragged draw):

```python
def _completion_seeds(seed, store, lead, rows, old, k, width):     # HOST: (lead)+(rows, width) Gaussian columns
    """Columns old..old+k-1 of one keyed draw per store, at the padded shape (slot s seeded by column s)."""
    G = np.random.RandomState([seed, _SEED_TAGS[store]]).standard_normal(lead + (rows, width + old.max()))
    take = old[..., None] + np.arange(width)                       # slot-indexed: fresh along a chain of starts
    return np.take_along_axis(G, take[..., None, :], axis=-1)

# the up store, as the other three:
P_U = _unfold(_embed(U0, (rT, Na, rT)), -2)
seeds_U = _completion_seeds(seed, 'up', P_U.shape[:-2], P_U.shape[-2], mU0.sum(-1), kU, Ka)
new_U = linalg.pad_safe_pinned_completion(P_U, mU0, xnp.asarray(seeds_U, dtype=dtype), prefix_mask(kU, Ka), real_U)
```

Cost: `TestStartChains` at :282 would compare against a uniform convention instead of the ragged one. A start would
differ between layers even on identical frames, which is the documented situation already. The seed key would no
longer include the mode (one draw per store over all cores), but a mode key can stay if wanted. Unsure:
`test_uniform_padded_frame.py` may have other per-element comparisons to the ragged start that I did not read.

**The edge, in two constructions.** The ragged edge uses `pinned_leading_columns`: an SVD of `Y⊥`, then QR
completion. The uniform edge uses one SVD of `[Ā | Y⊥/(4‖Y⊥‖)]` and a one-hot. Both are valid completions spanning
the leading directions when `Y⊥` has enough rank, and they differ where it does not. A reader has to check two
arguments: the 1/4 scaling argument (`padded_frame_internals.md`, "The edge"), and the QR-completion argument in the
`pinned_leading_columns` docstring. A uniform twin that follows the ragged construction would read as one piece of
mathematics: `pad_safe_svd` of `Y⊥` masked, then `pad_safe_pinned_completion(Ā, U, k-mask, rows)`. Its cost is a
second factorization (a QR) per edge. Whether that costs compile time or run time that matters: not determined.

---------------------------------------------------------------------------------------------------------------

## 6. Threading and instrumentation

### 6.1 `timing`, followed from `newton_cg(timing=True)`, ragged

| # | Function | What it does with `timing` |
|---|---|---|
| 1 | `t3toolbox/optimizers.py:371` `newton_cg` | accepts and forwards it |
| 2 | `backend/optimization/optimizers.py:2053` `newton_cg` | uses it for its own phase clock, and forwards it to `_padded_start` (:2298) and `_cone_reference` (:2357) |
| 3 | `optimizers.py:1049` `_padded_start` | **passes unchanged** |
| 4 | `optimizers.py:1069` `_aligned_padded_frame` | **passes unchanged**; checks the member returned 4 elements (:1091-1097) |
| 5 | `geometry.py:419` `ManifoldGeometryOps.aligned_padded_frame` | **passes unchanged** (:464-465) |
| 6 | `padded_frames.py:784` `_fv_aligned_padded_frame` | turns it into `clock = []` (:833), synchronizes the start (:834-835) |
| 7 | `padded_frames.py:724` `_aligning_pass` | appends the pass's seconds after `tree_block_until_ready` (:743-747) |

Three functions pass it unchanged on the ragged path. To serve it, the module has a **public/private pair**:
`fv_aligned_padded_frame` :758 (24 lines) only calls `_fv_aligned_padded_frame` :784 with `timing=False` and drops
the third element. Its 15-line signature is repeated in full. The same pair exists in the uniform file (:930 / :957).

### 6.2 The uniform clock

From `geometry.py:967` (passes `timing` unchanged, :1018-1019):

| # | Function | What it does with the clock |
|---|---|---|
| 1 | `_ufv_aligned_padded_frame` :957 | `clock = [] if timing and not jitted else None` (:1024) |
| 2 | `_ufv_aligned_loop_kernel` :878 | refuses a clock under `use_jit` (:900-902); synchronizes (:911-912); puts the clock in the 9-tuple `statics` (:914) and in the `at` lambda (:918) |
| 3–6 | `_oversampled_body` :784, `_pairs_body` :803, `_final_pass` :817, `_single_body` :842 | **pass it unchanged**, inside `statics`, bound by `functools.partial` |
| 7 | `_aligning_pass` :761 | unpacks the 9-tuple, appends seconds (:776-780) |

So the clock passes unchanged through five functions and a positional tuple. The 9-tuple `statics` (:762, :774) also
carries `project`, `hint`, `shape`, `masks`, `split`, the output ranks, `sharing` and `update`, so every body needs
it.

### 6.3 The movement record and the four-element return

- **The record exists in two forms (test 7).** Ragged: a tuple with one `C`-shaped array per pass that ran
  (:836-857). Uniform: one `(max_passes,)+C` array, NaN after the last pass (:910, written by `_record` :750), because
  a jitted loop needs a static shape. The uniform record also has two empty forms: `(0,)+C` when `max_passes == 0`
  (:1012), but `(max_passes,)+C` of NaN when there is nothing to complete (:1014). The ragged layer returns `()` for
  both (:823).
- **The four-element return** `(frame, centers, movements, seconds)` is the geometry member's protocol. It is
  checked at `optimizers.py:1091`, and `padded_start` reduces it to three (`optimizers.py:1035`). The
  `seconds` element exists for `timing` alone.

---------------------------------------------------------------------------------------------------------------

## 7. The hardest cases

### 7.1 One ragged alignment pass

Quoted in full in §3, with a rewrite sketch in §3.7. In short, the mathematics is in good per-edge units, and
the wiring between them is positional and spread out.

### 7.2 One uniform alignment pass

Discussed in §4. The current code is `utv_align_padded_frame` :615-710 plus `_utv_align_kernel` :521-612 plus 16
helpers. Hard because of 35 openings at depth 7, six bitwise duplicates, the `(D, L, R, U)` host order beside the
physical `(D, U, L, R)`, and 78 lines of checks and preparation before a one-line kernel call. Rewrite: §4.4.

### 7.3 The uniform schedule

The mathematics is the note's Algorithm 3. The ragged code states it directly:

```python
# padded_frames.py:837-857 (docstrings removed; left column = file line)
 837      for it in range(n_over + 1):                                # the oversampled passes, then the truncating pass
 838          out = (None, None) if it < n_over else target
 839          frame, movement = _aligning_pass(step, frame, hint, project, old, out, sharing, _STORE_LETTERS, clock)
 840          movements.append(movement)
 841      if alternate:                                               # (('D', 'L'), ('U', 'R')) pairs while a whole pair
 842          stop = False                                            #   fits; the stop is tested after each pair (both
 843          while not stop and len(movements) + 2 <= max_passes:    #   below tol)
 844              for update in _COLOURS:
 845                  frame, movement = _aligning_pass(step, frame, hint, project, old, target, sharing, update, clock)
 846                  movements.append(movement)
 847              stop = _peak(movements[-2:]) < tol
 848          if not stop and len(movements) < max_passes:            # an odd remainder: one final ('D', 'L') pass
 849              frame, movement = _aligning_pass(step, frame, hint, project, old, target, sharing, _COLOURS[0], clock)
 850              movements.append(movement)
 851      else:                                                       # all-store passes, the stop tested after each (the
 852          stop = _peak(movements[-1:]) < tol                      #   truncating pass included)
 853          while not stop and len(movements) < max_passes:
 854              frame, movement = _aligning_pass(step, frame, hint, project, old, target, sharing, _STORE_LETTERS, clock)
 855              movements.append(movement)
 856              stop = _peak([movement]) < tol
 857      return frame, tuple(movements), None if clock is None else tuple(clock)
```

The uniform code states it through these pieces:

```python
# uniform_padded_frames.py:784-868 (docstrings removed; left column = file line)
 784  def _oversampled_body(
 785          statics:  typ.Tuple,   # as _aligning_pass, at the working structure, all four stores
 786          i:        typ.Any,     # the pass index
 787          state:    typ.Tuple,   # (cores, movements)
 788  ) -> typ.Tuple:
 790      cores, movements = state
 791      cores, _, movement = _aligning_pass(statics, cores)
 792      return cores, _record(movements, i, movement)
 793  
 794  
 795  def _pairs_cond(
 796          state:  typ.Tuple,   # (pass index, cores, movements, stop, tol, max_passes)
 797  ) -> NDArray:                # 0-d bool: run another (('D', 'L'), ('U', 'R')) pair
 799      i, _, _, stop, _, cap = state
 800      return ~stop & (i + 2 <= cap)
 801  
 802  
 803  def _pairs_body(
 804          statics:  typ.Tuple[typ.Tuple, typ.Tuple],   # the ('D', 'L') and ('U', 'R') statics, at the target structure
 805          state:    typ.Tuple,                         # (pass index, cores, movements, stop, tol, max_passes)
 806  ) -> typ.Tuple:
 809      xnp, _, _ = get_backend(True, tree_contains_jax(state[1:3]))
 810      i, cores, movements, _, tol, cap = state
 811      cores, _, a = _aligning_pass(statics[0], cores)
 812      cores, _, b = _aligning_pass(statics[1], cores)
 813      movements = _record(_record(movements, i, a), i + 1, b)
 814      return i + 2, cores, movements, xnp.maximum(xnp.max(a), xnp.max(b)) < tol, tol, cap
 815  
 816  
 817  def _final_pass(
 818          statics:  typ.Tuple,   # the ('D', 'L') pass's statics
 819          state:    typ.Tuple,   # (pass index, cores, movements, stop, tol, max_passes)
 820  ) -> typ.Tuple:
 822      i, cores, movements, stop, tol, cap = state
 823      cores, _, movement = _aligning_pass(statics, cores)
 824      return i + 1, cores, _record(movements, i, movement), stop, tol, cap
 825  
 826  
 827  def _no_pass(
 828          state:  typ.Tuple,
 829  ) -> typ.Tuple:
 831      return state
 832  
 833  
 834  def _single_cond(
 835          state:  typ.Tuple,   # (pass index, cores, movements, stop, tol, max_passes)
 836  ) -> NDArray:                # 0-d bool
 838      i, _, _, stop, _, cap = state
 839      return ~stop & (i < cap)
 840  
 841  
 842  def _single_body(
 843          statics:  typ.Tuple,   # the all-store pass's statics, at the target structure
 844          state:    typ.Tuple,
 845  ) -> typ.Tuple:
 847      xnp, _, _ = get_backend(True, tree_contains_jax(state[1:3]))
 848      i, cores, movements, _, tol, cap = state
 849      cores, _, movement = _aligning_pass(statics, cores)
 850      return i + 1, cores, _record(movements, i, movement), xnp.max(movement) < tol, tol, cap
 851  
 852  
 853  def _fori(n, body, state, use_jit):
 855      if use_jit:
 856          import jax
 857          return jax.lax.fori_loop(0, n, body, state)
 858      for i in range(n):
 859          state = body(i, state)
 860      return state
 861  
 862  
 863  def _cond(pred, true_fn, false_fn, state, use_jit):
 865      if use_jit:
 866          import jax
 867          return jax.lax.cond(pred, true_fn, false_fn, state)
 868      return true_fn(state) if bool(pred) else false_fn(state)
```

```python
# uniform_padded_frames.py:900-927 (docstrings removed; left column = file line)
 900      if clock is not None and use_jit:
 901          raise ValueError('_ufv_aligned_loop_kernel: the per-pass clock is eager only (under use_jit=True it would time '
 902                           'the trace, not the passes); pass clock=None')
 903      old_frame_data, hint = rebuild_static(dynamic, skeleton)
 904      working, target, sharing, seed, n_over, max_passes, alternate, level_widths = schedule
 905      working, target = tuple(tuple(np.asarray(r) for r in ranks_) for ranks_ in (working, target))
 906      frame, split = ufv_padded_frame(old_frame_data, *working, sharing=sharing, seed=seed)
 907      xnp, _, _ = get_backend(True, tree_contains_jax(frame[:4]))
 908      shape, masks = frame[4], frame[5]
 909      C = tuple(frame[0].shape[1:-2])
 910      movements = xnp.full((max_passes,) + C, np.nan, dtype=frame[0].dtype)
 911      if clock is not None:
 912          tree_block_until_ready((frame[:4], movements))          # pass 1 starts synchronized
 913  
 914      statics = (project, hint, shape, masks, split, (None, None), sharing, _STORE_LETTERS, clock)
 915      cores, movements = _fori(n_over, ft.partial(_oversampled_body, statics), (tuple(frame[:4]), movements), use_jit)
 916      cores, masks, movement = _aligning_pass(statics[:5] + (target,) + statics[6:], cores)   # the truncating pass
 917      movements = _record(movements, n_over, movement)
 918      at = lambda update: (project, hint, shape, masks, split, (None, None), sharing, update, clock)
 919      if alternate:
 920          state = (xnp.asarray(n_over + 1), cores, movements, xnp.asarray(False), tol, max_passes)
 921          state = xwhile(_pairs_cond, ft.partial(_pairs_body, (at(_COLOURS[0]), at(_COLOURS[1]))), state, use_jit)
 922          state = _cond(_single_cond(state), ft.partial(_final_pass, at(_COLOURS[0])), _no_pass, state, use_jit)
 923      else:
 924          state = (xnp.asarray(n_over + 1), cores, movements, xnp.max(movement) < tol, tol, max_passes)
 925          state = xwhile(_single_cond, ft.partial(_single_body, at(_STORE_LETTERS)), state, use_jit)
 926      compact = ufv_compact_frame(tuple(state[1]) + (shape, masks), level_widths)
 927      return tuple(compact[:4]) + (state[2],)
```

**What makes it hard.**
- The schedule's ten lines are spread over nine functions (test 2).
- The per-pass constants travel as a positional 9-tuple. `at(update)` (:918) builds it with the output ranks
  `(None, None)`, meaning "the frame's own". That is the target only because the truncating pass at :916 has
  already run and rebound `masks`, which `at` then captures. A reader has to see both lines to know which ranks the
  pair passes keep (tests 5, 6).
- Two near-identical branch pairs, `_pairs_cond`/`_pairs_body` and `_single_cond`/`_single_body` (test 7).
- `_fori` and `_cond` are local siblings of `common.xwhile` (`base/common.py:351`), so the reader learns three
  dispatch wrappers in two places.

**Rewrite sketch.** Unify the two branches as "rounds". A round is the tuple of updates run between stop tests:
`(('D','L'), ('U','R'))` with `alternate`, `(('D','U','L','R'),)` without. The ragged loop becomes:

```python
rounds = _COLOURS if alternate else (_STORE_LETTERS,)
stop = (not alternate) and _peak(movements[-1:]) < tol        # today's behaviour: see §9, first item
while not stop and len(movements) + len(rounds) <= max_passes:
    for update in rounds:
        frame, movement = _aligning_pass(step, frame, hint, project, old, target, sharing, update, clock)
        movements.append(movement)
    stop = _peak(movements[-len(rounds):]) < tol
if alternate and not stop and len(movements) < max_passes:     # an odd remainder: one final ('D', 'L')
    frame, movement = _aligning_pass(step, frame, hint, project, old, target, sharing, _COLOURS[0], clock)
    movements.append(movement)
```

The uniform loop then has one condition and one body: `cond = ~stop & (i + len(rounds) <= cap)`, with a body that
runs the round's passes. The final pass stays a `cond`. This removes `_single_cond`, `_single_body` and one branch
of `_ufv_aligned_loop_kernel`. Moving `_fori` and `_cond` beside `xwhile` in `base/common.py` (as `xfori`, `xcond`)
puts the eager/jit loop vocabulary in one place. Passing `update` and the output ranks to `_aligning_pass` as their
own arguments, with only the per-loop constants bound, makes each call say which pass it is.

**Cost.** The round tuple is static, so nothing new is traced, and the compiled program for `alternate=True` is
the same. With `alternate=False` the stop after the truncating pass is kept explicitly (first
line). Unsure: whether lax accepts the round body's inner Python `for` over a static tuple of updates with
different `update` statics. It should, since each update gives the same carry shapes; this is what `_pairs_body`
already does with two.

### 7.4 The uniform start

`ufv_padded_frame` :172-262 (91 lines), quoted in part:

```python
# uniform_padded_frames.py:222-262 (docstrings removed; left column = file line)
 222      # -- Tucker: one completion per sharing group, batched over the groups (a group's key is its first mode)
 223      groups = tuple((i,) for i in range(d)) if sharing is None else sharing_module.validate_sharing(sharing, shape)
 224      for group in groups:
 225          if any(not np.array_equal(mD0[i], mD0[group[0]]) or not np.array_equal(kD[i], kD[group[0]]) for i in group):
 226              raise ValueError('sharing group %r: unequal old down masks or Tucker counts; a shared factor needs one '
 227                               'layout per group' % (group,))
 228      first = np.array([group[0] for group in groups])
 229      group_of = np.array([next(g for g, group in enumerate(groups) if i in group) for i in range(d)])
 230      seeds = np.zeros((len(groups),) + C + (N, Ka))
 231      old_D = mD0[first].sum(axis=-1)                                     # (G,)+C: the old Tucker widths
 232      for g, f in enumerate(first):                                       # host bookkeeping: each group's keyed stream,
 233          for index in np.ndindex(*C):                                    #   per stack element
 234              k = int(kD[(f,) + index])
 235              if k:
 236                  seeds[(g,) + index][:shape[f], :k] = _seed_rows('down', int(f), seed, int(old_D[(g,) + index]), k,
 237                                                                  shape[f]).T
 238      mN = prefix_mask(np.asarray(shape), N)                              # (d, N)
 239      new_D = linalg.pad_safe_pinned_completion(
 240          D0[first].swapaxes(-2, -1), mD0[first], xnp.asarray(seeds, dtype=dtype),
 241          prefix_mask(kD[first], Ka), mN[first].reshape((len(groups),) + (1,) * len(C) + (N,)))
 242      D = xnp.concatenate([D0[first[group_of]], new_D[group_of].swapaxes(-2, -1)], axis=-2)   # tied within groups
 243  
 244      # -- left cores 0 .. d-2: new columns in the (a, n) unfolding; left[d-1] is the carrier
 245      P_L = _unfold(_pad_trailing(L0[:d - 1], (rT, nT, Rb)), -1)
 246      seeds_L, real_L = _store_seeds('left', np.arange(d - 1), mL[:d - 1], mD[:d - 1], mL0[1:d], kL[1:d], Kb, seed)
 247      new_L = _store_completion(P_L, mL0[1:d], seeds_L, real_L, kL[1:d])
 248      L = xnp.concatenate([xnp.concatenate([P_L, new_L], axis=-1).reshape((d - 1,) + C + (rT, nT, rT)),
 249                           _pad_trailing(L0[d - 1:], (rT, nT, rT))], axis=0)
 250      # -- right cores 1 .. d-1: new rows in the (n, b) unfolding; right[0] is the carrier
 251      P_R = _unfold(_pad_trailing(R0[1:], (Rb, nT, rT)), -3)
 252      seeds_R, real_R = _store_seeds('right', np.arange(1, d), mD[1:], mR[2:], mR0[1:d], kR[1:d], Kb, seed)
 253      new_R = _store_completion(P_R, mR0[1:d], seeds_R, real_R, kR[1:d])
 254      R = xnp.concatenate([_pad_trailing(R0[:1], (rT, nT, rT)),
 255                           xnp.moveaxis(xnp.concatenate([P_R, new_R], axis=-1).reshape((d - 1,) + C + (nT, rT, rT)),
 256                                        -1, -3)], axis=0)
 257      # -- up cores, all modes: new up slots in the (a, b) bond space
 258      P_U = _unfold(_pad_trailing(U0, (rT, Na, rT)), -2)
 259      seeds_U, real_U = _store_seeds('up', np.arange(d), mL[:-1], mR[1:], mU0, kU, Ka, seed)
 260      new_U = _store_completion(P_U, mU0, seeds_U, real_U, kU)
 261      U = xnp.moveaxis(xnp.concatenate([P_U, new_U], axis=-1).reshape((d,) + C + (rT, rT, nT)), -1, -2)
 262      return (D, U, L, R, tuple(int(n) for n in shape), (mD, mU, mL, mR)), (Na, Rb)
```

```python
# uniform_padded_frames.py:89-114 (docstrings removed; left column = file line)
  89  def _store_seeds(
  90          store:   str,       # 'up' | 'left' | 'right'
  91          keys:    NDArray,   # HOST int, (M,): each core's mode
  92          rows_a:  NDArray,   # HOST bool, (M,)+C+(wa,): the matricization's or unfolding's first row slot, real slots
  93          rows_b:  NDArray,   # HOST bool, (M,)+C+(wb,): the second row slot (a-major rows)
  94          pins:    NDArray,   # HOST bool, (M,)+C+(w,): the old columns' mask (its sum: the old width)
  95          count:   NDArray,   # HOST int, (M,)+C: the new columns
  96          width:   int,       # the completion block's width, >= every count
  97          seed:    int,
  98  ) -> typ.Tuple[
  99      NDArray,   # seeds. HOST float, (M,)+C+(wa*wb, width): the ragged convention's seed rows at the real rows, junk zero
 100      NDArray,   # the real rows. HOST bool, (M,)+C+(wa*wb,)
 101  ]:
 104      lead = rows_a.shape[:-1]
 105      wa, wb = rows_a.shape[-1], rows_b.shape[-1]
 106      real = (rows_a[..., :, None] & rows_b[..., None, :]).reshape(lead + (wa * wb,))
 107      old = pins.sum(axis=-1)
 108      seeds = np.zeros(lead + (wa * wb, width))
 109      for index in np.ndindex(*lead):                                     # host bookkeeping, per core and element
 110          k = int(count[index])
 111          if k:
 112              r = np.flatnonzero(real[index])
 113              seeds[index][r, :k] = _seed_rows(store, int(keys[index[0]]), seed, int(old[index]), k, r.size).T
 114      return seeds, real
```

**What makes it hard.** The mathematics is "per store, complete the old block with seeds" (`fv_padded_frame`
:317-326, ten lines). Here it is interleaved with the reproduction of the ragged draw: host loops over stack
elements (:232-237, :109-113), the real-row placement (:106), and the per-store unfold/fold geometry for three
different output slots (:245-261, each with its own reshape and moveaxis). The validation of the sharing groups
(:224-227) sits in the middle of the Tucker store. Rewrite: §5, the "uniform start without the reproduction". The
per-store pattern could also become a loop over `(store, axis)` pairs, as the ragged `_padded_core` already is
(one function for up, left and right, :184).

**Cost.** Stated in §5.

---------------------------------------------------------------------------------------------------------------

## 8. Habits

Each is stated as guidance for new code here, with sites.

1. **Pass arguments to a per-core body by name, at the point where they are sliced.** A body that unpacks a
   positional tuple of many arrays, built by a caller as parallel comprehensions, makes the reader count positions.
   Sites: `_up_edge` :579 against :695-700 (13 positions); `_left_edge_step` :526 against :676-681 (11);
   `_utv_align_kernel` :535 against :699-707 (a 6-tuple of 4-tuples). In the ragged layer the scan form buys nothing
   (`ragged_scan` is a Python loop).
2. **Write a function once for all leading batch axes.** `contract`'s uppercase group absorbs any number of leading
   axes, so a `_d` twin with `'dC…'` strings repeats the function. Sites: `_new_coordinates_d` :272, `_u_content_d`
   :357, `_u_up_messages` :369, `_u_down_messages` :381, `_u_edge_d` :331.
3. **One order for the stores.** The physical order `(D, U, L, R)` is the frame's. A second order (message order
   `(D, L, R, U)`) for the same four things invites a silent swap. Sites: `utv_align_padded_frame` :699-706 and its
   unpack at :535.
4. **Bundled positional statics.** Per-pass constants in an unnamed 9-tuple (`_aligning_pass` :774, built at :914
   and :918), a schedule 8-tuple (:904, :1020-1022), a host 6-tuple (:535, :707). Each unpack site depends on the
   build site's order.
5. **A flag that selects between two computations, carried as data or as twin functions.** `on` as a per-core
   tuple of booleans (:669, :681, :691, :700); four 6-line wrappers `_u_{left,right}_edge{,_transport}_step`
   (:434-492) for one boolean.
6. **A public function and a private twin that differ by one instrumentation flag**, with the signature repeated in
   full: `fv_aligned_padded_frame` :758 / `_fv_aligned_padded_frame` :784; `ufv_aligned_padded_frame` :930 /
   `_ufv_aligned_padded_frame` :957.
7. **The same structural check written at every layer.** Sharing groups must have one Tucker width: :310-315,
   :636-640, uniform :224-227, :678-684. Containment of old in target: :307 (`_require_contains`), :626-633, uniform
   :204-208, :670-673, :1002-1007. Each is short, but each pushes the mathematics further down its function.

---------------------------------------------------------------------------------------------------------------

## 9. Models

- **`_fv_aligned_padded_frame` :825-857**, the ragged schedule. It is the note's Algorithm 3 almost line for line:
  a `for` over the oversampled and truncating passes, a `while` over pairs, the odd remainder, and the stop on
  `_peak`. Plain control flow; each pass is one call.
- **`_edge` :398-413.** `P = pinned_leading_columns(Ā, Y, k1); o = Pᵀg_old; movement = ‖g_old − Po‖`: three lines,
  each a formula of the note (§6, after eq. (edge)).
- **`_edge_content` :383-395.** `Y = [g_old Φ_P + g_new | g_old Ξ]`, with the sharing members side by side, which
  is the mathematics of a shared factor's edge.
- **The four message bodies :416-491.** Each builds `V_b`, then `Φ = ⟨V_b, F⟩`, then `Ξ = root([W | rows])`. One
  shape, repeated per edge kind, matching the note's message table.
- **`fv_padded_frame` :317-326.** One line per store, the carriers embedded on their own lines with the comment
  "old content only".
- **`linalg.pinned_completion` / `pinned_leading_columns`.** Named for what they compute. Their docstrings state the
  degenerate behaviour (rank below `k` gives a valid completion, no tolerance). The degenerate-point goal is
  handled in exactly one place.

What they do right: each function is one formula or one step of an algorithm the note states. Arguments are named
arrays, not bundles. The control flow is visible.

---------------------------------------------------------------------------------------------------------------

## 10. Deviations from a clean specification

1. **The truncating pass can stop the loop when `alternate=False`.** Ragged :852 tests
   `stop = _peak(movements[-1:]) < tol` right after the truncating pass, and the uniform layer does the same at
   :924. The user doc says "The truncating pass never stops the loop" without qualification
   (`docs/aligned_padded_frame.md:64-65`), and the note says "The stop is tested on pairs only, never on the
   truncating pass" (`padded_frame_cone.tex:414`). Either the docs or the code is off for `alternate=False`.
2. **A compatibility message for the 2026.4.0 letter scheme** in `_update_stores` :67-70, with tests at
   `tests/backend/test_uniform_padded_frame.py:522-524`. Compatibility with earlier versions is don't-care.
3. **The pinned truncated SVD in two constructions** (ragged SVD then QR; uniform stacked SVD with 1/4 scaling plus
   a one-hot), §5.
4. **The movement record in two forms**, and two different empty forms in the uniform layer (:1012 against :1014),
   §6.3.
5. **Two store orders** in the uniform pass, §4.3.
6. **The uniform down edge computes `o` and the movement once per group, then discards and recomputes them per
   member** (:573, :576-578). The ragged layer computes them per group (:508) and broadcasts. These agree only for
   tied factors, which every padded frame has. The redundancy obscures which object is per group.
7. **The block layout's split `(Na, Rb)` is in the public uniform API** (`UT3Frame.padded` returns it and
   `UT3Tangent.align_padded` takes it, per `docs/aligned_padded_frame.md` "The uniform layer"). This is a layout
   fact a caller must carry between two calls.
8. **Legitimate special cases, noted so they are not mistaken for deviations:** the carriers `left[d-1]` and
   `right[0]` are never completed, because they hold the base point (:322-325, :702-703). The empty frame has
   `Na = 0`, `Rb = 1`, so the zero point needs no special case.
9. **A stale phrase in a test comment:** `tests/test_dispatch.py:3275` says "as the uniform loop will call it" of the
   jitted kernel. The loop jits the whole loop instead (§4.3).

---------------------------------------------------------------------------------------------------------------

## 11. Not determined

- Whether any caller outside the library jits `_utv_align_kernel` alone (if none, the `partition_static` round trip
  in `utv_align_padded_frame` is a layer with no use of its own).
- Whether the uniform edge rewritten as the ragged construction (pad-safe SVD of `Y⊥`, then a pad-safe pinned QR)
  would cost noticeable compile time or run time at large `d`.
- Whether `tests/backend/test_uniform_padded_frame.py` holds other comparisons of the uniform start to the ragged
  convention beyond `TestStartChains` (:256-284). I read only that class and :520-545.
- Whether Nick's scan-body rule would allow `functools.partial` for the transport flag in the uniform sweeps
  (§4.4 item 3). That is a ruling, not a fact.
- Whether `alternate=False` stopping after the truncating pass is intended (§10 item 1).
