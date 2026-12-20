# Response, round 2

1. SHOULD FIX, uniform `ones` takes no ranks: confirmed on both exports. `UniformTuckerTensorTrain.ones((4, 5, 6), 2, 3)` raises `TypeError: 'int' object is not iterable`, and `zeros`/`randn` with `2, 3` give `tt_ranks` `[3 3 3 3]`. The text now reads "`randn` and `zeros` also take a number for all ranks".
2. CONSIDER, `has_minimal_ranks` placement: I moved the sentence into the lead-in of the from-tensor-train block, which is the block that prints it.
3. CONSIDER, duplicate shapes print: I dropped the `[B.shape ...]` line and its output and kept `core_shapes`.
4. CONSIDER, source wrapping: I rewrapped the long prose lines and split the long `t3svd_dense` call in the stacked program over two lines. Only table rows and link-only lines remain long.

The page is now 950 lines. After `--update` the outputs are unchanged apart from the removed line, and the guard prints "ok" on both exports.
