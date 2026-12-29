# `save`, `load`: report

`tests/uniform/test_save_load.py` (12 tests) and `tests/uniform/test_backend_save_load.py` (7 tests), about 5 s together, half of it one table of refusals. They also
pass at three other seeds. The run that matches arguments and returns against the signatures has no finding.

The claim is one law: `load` returns what `save` was given, namely the class, the mode sizes, the widths, the masks, and the numbers at the real slots. It holds for all seven classes
and every kind of stack tried. One test is an expected failure (finding 1).

## Found in the library

**1. A name without `.npz` does not load if a folder or a file has that very name.** `save('run', ...)` writes `run.npz`, but `load('run')` looks for `run` first. With a folder `run`
beside it, `load` raises `IsADirectoryError`. With a saved file `run` beside it, `load` returns that one's object, and no error:

```python
x, m = ut3.randn((4, 5, 6), 2, 2);  y, my = ut3.randn((7, 8), 2, 2)
with open('x', 'wb') as f:
    ut3.save(f, x, m)              # the file 'x'
ut3.save('x', y, my)               # the file 'x.npz'
ut3.load('x')[0].shape             # (4, 5, 6): not what save('x', ...) saved
```

The docstring of `load_core_families` says "so the name given to `save` loads". The cause is in `backend/base/common.py`, in `load_core_families` and `saved_kind`, so every `load` of the
library is affected, by reading the code; I ran the uniform one. Looking for `run.npz` first would mend it. Test: `test_name_that_another_file_has`, the silent case, marked an expected failure.

**2. A file that records no kind is read by any backend `load`, and what comes back need not fit the signature.** The docstrings of the typed ones say "A file of another kind of object
raises `ValueError`"; that is so only if the file names its kind. `ufv_save` without `kind=` writes one that does not:

```python
ufv_save(file, x.supercores, x.shape, masks.data)     # a T3's two arrays
ufv_frame_load(file)                                  # returns a "frame" of two arrays and two masks
```

Minor. Not tested, since what is wanted is a decision: a count of the arrays would settle most of it.

**3. A `.npz` file that is not the library's gives an obscure error.** `np.savez('a.npz', a=np.zeros(3))`, then `ut3.load('a.npz')`: "invalid literal for int() with base 10: ''". It does
raise `ValueError`. Minor, not tested.

**4. Two objects saved one after the other into one open file: `load` returns the last, wherever the file stands.** Each `np.savez` writes an archive, and the reader looks for its
directory from the end of the file. Nothing says it should work; a line in the docstring of `save`, one object to a file, would do. Not tested.

## Results that stand only in the tests

None.

## The older tests

| Older test | Here |
|---|---|
| `TestSaving::test_uniform_objects`, `test_no_masks`, `test_an_open_file`, `test_a_name_without_its_ending` | covered, at the real slots and to a tolerance in place of bit by bit over the padding too |
| `::test_ragged_objects`, and the calls of `t3t.save`, `t3t.load` in the others | left out: tests of `t3toolbox/saving.py`. **They have no other home, so they stay when the rest of this file goes** |
| `::test_to_jax` | `use_jax=True` is covered. Saving an object that is on jax is left out, since numbers are tested in numpy. `tests/test_dispatch.py` has no row for it: it needs one before this test goes |
| `::test_files_of_the_classes_that_hold_their_masks` | left out: those classes are to be removed. The sentence on them in the docstring of `load` goes with them |
| `::test_refusals` | covered for `ut3.save` and `ut3.load`; that a refused `save` writes nothing was added from here |
| `::test_the_backend` | covered, with every pair of a file and a load of another kind |
| `TestSaveLoad`, four tests | covered. That the masks come back boolean was added from here |
| `TestSaveLoadRefusesAnotherClass` | covered for the uniform kinds. Its ragged half tests the ragged classes |

**For the maintainer:** `test_file_that_names_no_kind` holds `ut3.load` to reading files from before the kind was recorded, by their layout written out. Only a comment in the code states that ability. If
such files need not be read after the next release, the test goes with the branch.

## The fault script

All 31 planted faults are seen, no test depends on an allowed change, and no line needs an answer. "None to make" is the script's "nothing to change": a `save` returns nothing, and `junk`
finds no `UT3Supercores` in what a backend function returns. The table is of the revised tests.

| Function | Faults, all red | `nudge` | `junk` |
|---|---|---|---|
| `save` | `forget:masks` | none to make | none to make |
| `load` | `ignore:use_jax`, `force:use_jax=True` | ok | ok |
| `ut3_save` | `forget:masks` | none to make | none to make |
| `ut3_load` | `ignore:use_jax`, `force:use_jax=True` | ok | none to make |
| `ut3_corewise_save` | `forget:masks`, `ignore:covector`, `force:covector=True` | none to make | none to make |
| `ut3_corewise_load` | `ignore:use_jax`, `force:use_jax=True`, `ignore:covector`, `force:covector=True` | ok | none to make |
| `ufv_save` | `forget:frame_masks`, `ignore:kind` | none to make | none to make |
| `ufv_load` | `ignore:use_jax`, `force:use_jax=True`, `ignore:kind` | ok | none to make |
| `ufv_frame_save` | `forget:frame_masks` | none to make | none to make |
| `ufv_frame_load` | `ignore:use_jax`, `force:use_jax=True` | ok | none to make |
| `ufv_base_point_save` | `forget:frame_masks` | none to make | none to make |
| `ufv_base_point_load` | `ignore:use_jax`, `force:use_jax=True` | ok | none to make |
| `ufv_coordinates_save` | `forget:frame_masks`, `ignore:covector`, `force:covector=True` | none to make | none to make |
| `ufv_coordinates_load` | `ignore:use_jax`, `force:use_jax=True`, `ignore:covector`, `force:covector=True` | ok | none to make |

What the script cannot plant, an array or a kind that is mixed up, the round trips and the table of other kinds are there for.

## The guidance page and the reference module

- Nothing in the way. Both test files need, for the arrays of a vector with a stack `K`, the real slots repeated over `K`. The reference module does that in `_over_K` and
  `coordinate_real_slots(..., K)`; for a vector of the core space only the private `_over_K` does. I moved the mode axis next to `C` and broadcast, two lines in each file.
- The brief names `dev/units/uniform_masks/test_reports/` for this report; the earlier ones are in `dev/units/uniform_masks/tests/reports/`.

## After the check

The checker's 32 faults were replayed on the revised tests: each is now seen by at least one of the two files. Those that only the frontend file sees are planted in `uniform/saving.py`, or in the handling of
names and open files, or are the one on rank 0.

Changed:

| Item | What |
|---|---|
| G1 | a new test, `test_file_that_names_no_kind` |
| G2 | the file in memory starts with a header, and is read from behind it |
| G3 | a new test, `test_rank_zero`: a Tucker edge of a T3, a leg of a frame |
| G4 | `test_no_masks` gives vectors a stack `K` |
| G5 | the refusals of the backend draw vectors with a stack `K`, and each array in turn has a stack element too few |
| L | the expected failure now shows the silent case, an older file with that very name; the folder is in the comment beside it |
| H2 | the `partial` of `partial` is gone, the four are written out |
| D1 | the second test of `use_jax` for `ufv_load` is removed; the pairs that pass through it hold it, and the fault script agrees |

Not taken:

- A1: that a refused `save` writes nothing stays as one line in the test of the refusals. A test of its own would repeat the table.
- C1: the four files that `ut3_load` refuses for another reason too stay: leaving them out would need an exception in the table.
- H1: the `moveaxis` stays, with its comment. `coordinate_real_slots(..., K)` covers what is at a frame and not the vectors of the core space, so there would be two ways in place of one.
- G6: files of the classes that hold their masks are not tested, since those classes are to be removed.
- G3 in the backend file: rank 0 is tried through the frontend only. No function here treats a rank, so one place is enough.
