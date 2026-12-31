# New tests that the uniform package can be traced by jax

`tests/uniform/test_jit.py` (the package) and `tests/uniform/test_backend_jit.py` (the backend). Each row is traced with `jax.make_jaxpr`. Nothing is compiled
(checked by counting jax's compile messages over all rows but the 8 constructors: 0) and no number is compared.

| | package | backend |
|---|---|---|
| rows of `CALLS` | 294 | 228 |
| of these with masks: traced twice, masks as data and masks closed over | 200 | 91 |
| constructors, called with `use_jax=True` | 4 | 4 |
| calls that need the values of the masks: traced closed over, and refuse traced ones | 15 | 14 |
| names without a row | 47 | 17 |

Without a row, package: read from the shapes 16; a field or a part of one 12; an operator that refuses 6; Python bool or int 5; a file 2; `to_numpy` and `to_jax` 2;
and one each: `validate`, `shared`, `continuation_ranks` (Python numbers), `aligned_augmented_frame` (compiles its loop). A member name such as `d` stands for that
member of every class. Backend: a file 12; integers or read from the shapes 3; `ut3_continuation_ranks`; `ufv_aligned_augmented_frame`.

**The line in the backend.** Modules named `ut3_*`, `ufv_*`, `utv_*`, `uniform_*`, whole; functions so named in any other module; `packing` and
`basic_uniform_stack`, `basic_uniform_unstack`. The modules are found by walking the package, so a new one is seen. Left outside: `ranks` and the rest of
`stacking`, which serve both layers, and the classes of `optimization.geometry`, which come with the fits.

## Findings

Every function that should trace does, but for A. Four expected failures: A, and the three functions of B.

**A. `UT3Masks.narrowed` does not trace with the masks as data.** It asks `if new is not None and mask[..., new:].any()` (`masks.py`, line 290). The backend's
`ut3_narrowed` skips the same question for traced masks, and `UT3Supercores.narrowed` traces.

    jax.make_jaxpr(lambda m: m.narrowed(n=4))(masks)      # TracerBoolConversionError

**B. Three backend functions refuse traced masks by accident.** `ufv_augmented_frame`, `ufv_compact_frame` and `uniform_minimal` call `np.asarray` on them, and the
error is jax's `TracerArrayConversionError`. The others that need the values go through `host_masks`, whose `TypeError` says to close over the masks.

**C. On jax 0.4.30, `jax.make_jaxpr(f)(x, masks)` fails before `f` is called**, for every `f` that is given a `UT3Masks` (seen), and by the same code a `UT3FrameMasks`
(read, not tried alone). That version rebuilds the arguments from placeholders of its own, which `common._rebuilt` does not know:
"UT3Masks: self.tucker_edge_mask must have a bool dtype; got object". There `make_jaxpr` goes through `jax.jit(f).trace`, so `.lower` probably fails too (not
tried). The tests go around it by handing jax the bare arrays. jax 0.10 is not affected.

**D. One kind of refusal, two types of error.** `to_dense` and `tangent_to_dense` with an open leg refuse traced masks by a `ValueError`; the rest use a `TypeError`.
The package's test accepts both, and asks that the error is not one of jax.

**E. An older note is out of date.** `random_orthogonal_frame_like` is in `NOT_TRACED` of `tests/test_ut3_traced_masks.py`; it traces with traced masks, and has a row.
Like every `randn`, it draws once, while it is traced: the draw is a constant of the program.

## What the tests can and cannot see

I put `np.` for one `xnp.` at a time, at 24 random places of 365, in a scratch copy. 15 were caught by the rows, and a 16th (`ut3_ones`) by the test of the
constructors. One of the other 8 is inside the alignment loop, which has no row by decision. The 7 that pass:

| Place | Why |
|---|---|
| `np.zeros` of a static size, 4 times | a constant that is then joined to a traced array, so the result is on jax (I did not check that a row reaches each place) |
| `np.max`, `np.sum` of a tracer | numpy hands these to the array's own method, so the result is on jax. A numpy function does not always raise on a tracer |
| `np.result_type` | reads only the dtypes |

So the tests find what breaks a program, and not every `np.` that should be `xnp.`: the ones that pass do no harm under `jit`.

There is one problem, with the stacks `C = (2,)` and `K = (3,)`. No row is traced without a stack, except those for one element of it, and few with `masks=None` (2 in the package).

## Not taken over

| From | What | Why |
|---|---|---|
| both existing tables | the numbers, the count of programs, the three patterns of ranks | by the brief; a trace with the masks as data replaces the count |
| `test_ut3_traced_masks.py` | `test_masks_of_a_compiled_function`: masks that come back from `jit`, and masks as a static argument, equal by value | it needs `jax.jit` itself. **It would be lost if that file went** |
| `backend/test_traced_masks.py` | the run without a stack | one problem, not a grid |
| the reader's lines 3, 17, part of 7 | `jax.grad` of `inner`, `norm`, `to_dense`, and of sampling with respect to a closing vector | a gradient is another claim than a trace |
| line 8 | `compiled=False` in the sampling functions | by the brief. Under a trace the engine sets `compiled` aside, so a row would trace the same thing |
| line 18, second half | `gauge_residual` of 2.5 times a difference | a composition; each of its parts has a row |
| lines 21, 22 | stacking eagerly on jax with masks on the host; `UT3FrameMasks` made anew as a static argument | they are about eager jax and about the cache of `jit` |

All other calls of the two tables, and lines 1, 2, 4 to 6, 9, 10, 14 to 16, 19 and 20, have rows.

## Time

Both files together: 32 s in one process, while other work ran on the machine. jax 0.10, numpy 2.

| | |
|---|---|
| `test_jit.py`, masks closed over (215 traces) | 12.6 s |
| `test_jit.py`, masks as data (293 traces) | 8.0 s |
| `test_backend_jit.py`, masks as data (228 traces) | 4.9 s |
| `test_backend_jit.py`, masks closed over (105 traces) | 3.4 s |
| the constructors of the package | 0.5 s |
| building the inputs, once for each file | 0.4 s and 0.3 s |
| each of the other tests | below 0.3 s |

No row dominates. The slowest take 0.2 to 0.5 s: the retractions, `t3svd`, the consistency residual, an alignment step, and the Hessians with jets. The first row to use a
piece of jax pays for it. The reference values in numpy were 2.3 s of 13.7 s for the package's rows with the masks as data. On jax 0.4.30 with numpy 1.22 both files give the
same outcome, in 74 s. Without jax all 14 tests are skipped.

## For the next table

1. Write a row as `name: ('x m', function)`, the names of its inputs and the function. Most rows are then the function itself, and the test sees which inputs are masks.
2. Let the table list what is missing: start from `__all__` and the members of the classes, and give what has no row a reason.
3. Look at what comes out **inside** the trace. Everything that `jit` returns is a jax array, so a check outside cannot fail.
4. When a function is expected to refuse, ask that the error is not one of jax; `TracerArrayConversionError` is a `TypeError` too, and is the mistake you look for.
5. Look for options with a path of their own, and give each a row. Then put an `np.` in a copy of the library and see that the table fails.

`trace`, `check`, `check_row` and `JaxTestCase` are in `test_jit.py`, and `test_backend_jit.py` imports them from there. With a third table they belong in a file of their own.
