# `retract`: report

Tests: `tests/uniform/test_retract.py` (frontend, 13) and `tests/uniform/test_backend_retract.py` (backend, 11). Together about 5 seconds. They also pass at 12 other
seeds. No expected failures.

The retraction is a truncation, so it is tested by what every good one has: ranks within those of the point with an error within the bound of Oseledets, `x + v`
itself where that has the ranks of the point, and (frontend, whose docstring claims it) the order. The input is a consistent point whose frame is not
orthonormal, with four padded widths of which the bonds and Tucker edges differ, gaps, junk, and legs of ranks 2 and 3.

## Findings about the library

No wrong number was found.

**1. What the division by a power of 2 is for (finding 83) is the size of the point, not the size of the vector relative to it.** I replaced the divisor by 1 and
measured the relative error of `retract(x, v)` where `x + v` has the ranks of `x`, so that it should be exact. The table is over three seeds, two kinds of
point and the six coordinates.

| size of the centers of `x`, of `v` | with the divisor | without it |
|---|---|---|
| 1, 1 | 4e-15 at most | 3e-15 at most |
| 1, 1e-8 | 3e-15 at most | 3e-15 at most |
| 1, 1e8 and 1, 1e14 | 4e-15 at most | 3e-14 at most |
| 1e-17, 1e-17 | 3e-15 at most | 0.2 to 4: wrong |
| 1e17, 1e17 | 3e-15 at most | up to 20, for some of the coordinates |

The coordinates of the chain hold the last center as well, so for a small `v` the divisor is the size of `x`. The brief expected a vector much smaller or larger than
the point to show it; up to a ratio of 1e14 it does not. `test_exact_where_the_ranks_suffice` holds both: points of sizes 1e-17, 1 and 1e17 in one stack, each
with vectors of 1e-8, 1 and 1e8 times its size. It also sees a divisor taken over the whole stack, and one that junk in the padding sets.

**2. Docstrings.** That of `utv_retract` describes the function as the twin of the ragged `tv_retract` and "mirroring" it, which no longer defines it. It says
that shared factors stay "exactly tied"; the tests ask for this to rounding. The frontend says "the ranks of `p`" and does not say which, where the left and the
right rank of a bond differ; only the backend does (left, and down on the Tucker edges).

**3. The root of the sum of the squared tails does not bound the shared T3-SVD.** I had claimed it for `test_tied`, and the check is right that it is false.
The shared T3-SVD truncates the bonds first, `T -> T_1`, and then projects the modes, `T_1 -> P T_1`. The errors `T - T_1` and `T_1 - P T_1` need not be
orthogonal, since `P` moves `T_1` out of the space of the left bases, so their squares need not add up as in the sweep without groups. The example, two modes with one factor:

```python
A = [[.681, .156, -.302, .81], [1, .472, .673, -.46], [-.615, -.55, .188, -.707], [-.733, .709, -.029, -.207]]
# as a T3 whose Tucker cores are the identity, with legs of size 1
ut3.t3svd(x, masks, max_tucker_ranks=3, max_tt_ranks=2, sharing=('a', 'a'))      # error 1.5297; root of the squares 1.5145; sum 2.1329
```

The same two steps in plain numpy give the error 1.5297 as well, and an inner product of the two errors of 0.088. So the algorithm is as described and the bound
is what is wrong. **`test_sharing_truncation_bounds` in `tests/uniform/test_t3svd.py` asserts this bound**; it passes, on something that is not a theorem. In 3000 random
4 x 4 matrices with random caps the largest ratio of error to root was 0.99986, so a random draw hardly shows it.

## Results that stand only in these tests

- **Exact for one coordinate.** If only `V_i` or only `H_i` is not zero, `x + v` is the chain of `x` with `Vc_i + V_i` or `Hc_i + H_i` in its place. So it has at most
  the ranks of `x`, and a truncation to these loses nothing. This needs a consistent point, and up ranks no larger than the down ranks for `V_i`.
- **The bound with a group is the sum of the tails**, not the root of the sum of their squares (finding 3). A group has one tail, that of the unfoldings of its modes
  side by side: projecting all its modes with one basis makes an error whose square is at most the sum over the modes of the squared parts removed, which is the
  squared tail. A truncation at one edge is a projection of one side of it. At every other edge that multiplies the unfolding by a
  contraction from the left or the right, for a group each unfolding by its own, and so raises no singular value. By the triangle inequality the errors then
  add up to at most the sum of the tails of `x + v`, in whatever order the edges are truncated.
  It is a loose bound: in 40 draws of the test's kind the error was 0.34 to 0.52 of it, and it was itself 0.3 to 1.4 of the norm of `x + v`, so some draws would let a
  poor truncation through. What holds the tied numbers tightly is `test_tied_exact_where_the_ranks_suffice`, for vectors with one TT coordinate. A tied vector with
  `V` not zero is held by the loose bound only.
- **The consistent point** `random_point` is that of `test_frame_checks.py`, with the slots reordered and some that are not real put before them.
- **The order** is proved in `docs/retraction_order.md`. The part of the error in the tangent space is measured by its inner products with 20 random tangent vectors.
  At 24 seeds the errors at `t` and `t / 10` had ratios 100 and 986 to 1008; the test asks for 50 and 500. For tied factors the order is
  measured and not proved, and no signature or docstring of these two functions claims it, so no test does.

## The older tests

I read `test_retraction_scale.py`, and parts of the others, before writing the tests and not after, so for these the order of the brief was not kept.
After them I made the padding keep its size while the coordinates are scaled (`test_padding_does_not_set_the_scale`). Left out:

| What they check | Why not here |
|---|---|
| agreement with the ragged layer, its exact ranks included | the expected values are dense; ranks are held by the caps, the error bound and orthonormal cores |
| one tensor at two paddings; the widths settle in a loop | each padding is checked against the definition; the widths are in `test_masks` |
| the two blocks of the chain have comparable sizes (`assert_balanced`) | a means; what it is for is tested |
| single precision | not a subject |
| `jit` | a table kept elsewhere |
| a ragged point is refused | a law of all functions; the covector is kept |
| the shared geometry: untied points and vectors | another method; the backend's `shared_data` is tested here |

## The fault script

| Change | `retract` | `utv_retract` |
|---|---|---|
| forget the masks | red, seen | red, seen |
| ignore `shared_data` | | red, seen |
| nudge (wanted green) | green | green |
| junk (wanted green) | green | green, nothing to change |

No line needs an answer. By hand, in a copy of the library, these were seen by both files: no divisor, one divisor for the stack, Tucker caps one too high, bond caps
one too low, no caps on the bonds, the caps of the first stack element for all, `v` times 1.01, coordinates not masked. The backend file sees the
sharing dropped in the chain or in the SVD.

Not seen, and not a fault: the frame not masked. The chain is masked again before the SVD, and the padding of the frame does not enter the divisor.

## The type mode

Run on the two files, it gives one finding, which is on the committed list.

## The reference module and the guidance page

- A consistent point at a frame that is not orthonormal is needed here and in `test_frame_checks.py`, and now stands in three files. It could go in the reference
  module. `random_tangent(cls=ut3.UT3BasePointSupercores)` gives centers that describe no one tensor, for which `x + v` has no meaning.
- `tied_vector` is the third version of a tied tangent vector in the backend tests.
- The guidance page was clear.

## After the check

The check is `retract_check.md`; its marks are named below.

The tests now see all 33 faults of the check, which I ran again from the checker's copies: the frontend file sees every one, and the backend file every one that is within its
reach. They pass at 12 other seeds. The fault script was run again on both functions: every line has the outcome in the table above. The type mode still gives one finding,
on the list. The two files take about 5 seconds.

**Changed**

| Item | What changed |
|---|---|
| B1 | `test_tied` asks for the sum of the tails, with its argument in the docstring. See finding 3 |
| caps from right, caps from up, I1 | I had called these harmless, looking only at frames of T3s. At a general frame they break the signature. The zero tensor is a point at any frame, so `test_truncation` has `x = 0` at a `random_frame`, whose four families of ranks are independent; it asserts that right exceeds left and up exceeds down somewhere |
| bond caps at most `nD`, I2 | a case of `test_truncation` with Tucker edges of 2 and bonds of 4 |
| zero cap raised to one, I5 | `test_rank_zero`: down or left has rank 0 where `x + v` is not zero; the result is zero and has rank 0 there |
| masks that claim the ranks of `p`, basis vectors on padded slots, I3 | `test_left_orthogonal` has a point whose rank must drop from 4 to 3, which it asserts, and a zero point with the zero vector |
| `None` with one width, I4 | `test_every_slot_real` has the widths 4, 3, 5, 6 |
| frames compared with their padding | `test_equal_frames` |
| `masks` left out | `test_masks_are_required` |
| S2 | `test_zero` is three tests: the zero vector, `v = -x`, rank zero |
| I6 | one stored `N` for all inputs of the frontend's refusals |
| H2 | the docstring of `tied_vector` says why `S_i^T E` is a tied vector |
| not found, 3 and 4 | the backend refuses a wrong width of each of the four masks, and other slots within a group |

**Not taken**

| Item | Why not |
|---|---|
| S1, `test_masks` | the three are one statement, which arrays of booleans come back; apart they would build the same input three times |
| H1, `random_point` | the scalings make the frame a general one, and the order and number of slots tell left from right. A second copy is the price of two files that share only the reference module, where I would put it (last section) |
| a dead slot in `random_point`, to raise the ranks of one chain | the zero point at a random frame does the same and adds nothing to that helper |
