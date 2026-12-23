# U14. Unusual inputs: rank 0, `d = 1`, non-minimal points, uneven stacks

**Purpose.** What is left after U8, all but one item on the uniform layer. The maintainer's firm goal: degenerate points are handled
correctly (numerical rank below structural rank, non-minimal structural rank, boundary bonds not 1; rank continuation warm-starts at the
degenerate point with no jitter).

**Built with the maintainer, 2026-12-23:** items 1 to 5. A padded rank width is at least 1 by default; a cap of 0 gives rank 0, and a tolerance alone keeps at least 1; the uniform
tangent has a doubled-rank form at `d = 1`, its one core padded, so `retract`, `transport` and fits work there; item 4 was bookkeeping (the tensor is right, the ranks redundant, one more
`t3svd` removes them), and is said in `retract`'s docstring; item 5: `ut3_zipper_boundary` pairs the legs element by element. **Closed without a change:** 6 (the branches say that there is no bond
to sweep over), 7 (not reproduced, and not a fault: the maintainer, "what is important is that the frame defines a valid tangent space at the point"; frames of one point are not unique, and
making them equal between layers "is a fool's errand"). That `d = 1` was left out by his ruling, as older notes say, is in no record of his words: the refusal was an agent's, of 2026-06-30.

**The list as it stood, 2026-12-23.** It was to go with U8, but what is left is not about boundaries. The maintainer: "keep U14 open and we will deal with it later". Every case was run again
that day. The ragged layer handles all of them; nothing below gives a wrong answer without a word.

**Kind of session.** A short ruling with the maintainer, then independent work. **Size:** small. **Depends on:** nothing; item 1 is near U7 (padding).

## Items

`SR` = `dev/archive/simplification_surveys_2026-12-08/README.md`; `LF` = `dev/archive/howdoi_pages_2026-12-05/LIBRARY_FINDINGS.md`.

| # | What | Came from | Kind |
|---|---|---|---|
| 1 | **The uniform zero tensor.** Where every Tucker rank or every TT rank is 0, the default padded width is 0, and `t3svd`, and mostly `base_point` and `retract`, fail inside numpy (`all input arrays must have the same shape`; `zero-size array to reduction operation maximum`). Reproduce: `UniformTuckerTensorTrain.from_t3(TuckerTensorTrain.randn((4,5,6), (0,0,0), (1,0,0,1)))`. Where only some ranks are 0 all three work, so a padded width of at least 1 may be the whole fix (not tried). It matters most: the zero tensor starts a rank continuation | 2, 3 of the old list | I then F |
| 2 | **A rank cap of 0** gives rank 1 in `t3svd` on both layers: `truncated_svd` keeps at least one singular value. Keep, or allow 0? | LF S2 | D |
| 3 | **The uniform `retract` at `d = 1`** raises `NotImplementedError` (`utv_to_ut3`), by the maintainer's ruling. `t3svd` and `base_point` work | LF S15; SR T3 | D (reopen?) |
| 4 | **`retract` at a non-minimal point** may return ranks that are neither the frame's nor minimal: Tucker `(4,5,6)`, TT `(1,2,2,1)` gives Tucker `(4,5,2)`, on both layers. Not looked into | LF #58 | I |
| 5 | **A uniform stack whose elements have boundary legs of different sizes.** `x + x`, `transport` and `project_ambient` refuse it (`ut3_linalg._share_boundary_legs`, `ut3_masking.ut3_end_slots`), though each is defined element by element; `inner`, `norm`, `retract`, `t3svd` work. `x + x` worked before U8. An `'open'` leg is rightly refused: an axis needs one size. Added with the maintainer's word, 2026-12-23 | U8 | F |
| 6 | The special branches for `d = 1` (`t3_linalg.py`, `tv_operations.py`, `ufv_operations.py`): do the general formulas cover them? | SR T3 | I then B |
| 7 | The uniform orthogonal representation's `U` store differs between `jit` and eager (LF S7). Not looked into | U13, item 5 | I |

Settled since: `from_canonical` has legs of size 1 (U8); `has_numerically_minimal_ranks` is `False` on a zero tensor of positive ranks.

## Read first

`docs/tiers_and_preconditions.md` (minimal rank is a precondition of nothing); `docs/t3svd_minimal_ranks.md`;
`dev/archive/simplification_surveys_2026-12-08/survey2/R10_deviations.md` §2.1, §3.1, §3.12 (old names).

## Questions for the maintainer that belong here

1. Item 2: may a cap of 0 give rank 0?
2. Item 3: does the ruling on `d = 1` stand?
