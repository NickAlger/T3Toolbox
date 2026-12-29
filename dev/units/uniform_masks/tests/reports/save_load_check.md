# `save` and `load`: a check of the tests

Checked: `tests/uniform/test_save_load.py` (frontend, 10 tests, one an expected failure) and `tests/uniform/test_backend_save_load.py` (backend, 8).

- 30 faults were planted, chosen before the tests were read. The frontend file sees 20, the backend file 17. **Three are seen by neither.**
- The reading showed more gaps. Two of them were turned into faults afterwards, and neither file sees those either. They are listed apart, since they were chosen with the tests in view.
- One error of the library, which the expected failure already marks, is worse than that test shows: `load` can return an older object, with no error (part 2, L).
- On the unchanged library both files pass, at their own seed and at seeds 1 to 5.

## 1. The faults

Each is an edit of a copy of `t3toolbox/`, and was checked with an input of its own to change a result or a refusal. Where: S `uniform/saving.py`; T `backend/algebra/ut3_constructors.py`;
V `backend/algebra/ufv_operations.py`; C `backend/base/common.py`. The backend file does not test S, so "no" there is no reproach; likewise a frontend "no" for a `kind` or a check that only a
direct call of the backend can reach.

| Fault | What is wrong | Where | Frontend file | Backend file |
|---|---|---|---|---|
| `none_vector_refused` | `masks=None` fails for a vector or covector at a frame | S | seen | no |
| `none_corewise_accepted` | `masks=None` accepted for a vector of the core space | S | seen | no |
| `none_point_closes_legs` | `masks=None` for a point: the boundary legs are recorded with one real slot | S | seen | no |
| `corewise_covector_class` | a covector of the core space comes back as a vector | S | seen | no |
| `point_ignores_jax` | `use_jax` ignored for a base point only | S | seen | no |
| `wrong_object_silent` | `save` of a ragged T3 does nothing and says nothing | S | seen | no |
| `ragged_file_keyerror` | the file of a ragged T3 gives `KeyError`, not `ValueError` | S | seen | no |
| `old_file_refused_front` | `load` refuses a file that does not say what it holds | S | **no** | **no** |
| `stream_not_rewound` | an open file is left at its end when its kind has been read | C | seen | no |
| `stream_rewound_to_0` | an open file is put back to 0, not to where it was | C | **no** | **no** |
| `bare_name_not_found` | a name without `.npz` does not load | C | seen | no |
| `bare_path_object` | the same, for a `Path` only | C | seen | no |
| `no_overwrite` | an existing file is silently kept | C | seen | seen |
| `kindless_file_refused` | a file without a kind is refused where one is asked for | C | no | seen |
| `t3_any_kind` | `ut3_load` reads the file of a vector | T | no | seen |
| `t3_rank0_repaired` | `ut3_load`: an edge of rank 0 comes back with rank 1 | T | **no** | **no** |
| `t3_no_check` | a T3 and masks that do not fit are saved (check dropped in S and T) | S, T | seen | seen |
| `corewise_no_check` | the same for `ut3_corewise_save` (T only) | T | seen | seen |
| `corewise_prefix_masks` | the masks are stored as ranks, the gaps are lost | T | seen | seen |
| `corewise_vector_reads_covector` | a covector's file is read as a vector | T | no | seen |
| `corewise_jax_masks` | `use_jax` makes the masks jax arrays too | T | seen | seen |
| `corewise_int_masks` | the masks come back as integers | T | seen | seen |
| `frame_one_mode` | what is at a frame does not load if there is one mode | V | seen | seen |
| `jax_frame_only` | `use_jax` converts the frame and not the coordinates | V | seen | seen |
| `frame_right_mask_unchecked` | `ufv_frame_save` does not look at the right mask | V | no | seen |
| `point_masks_of_first` | a point's masks are those of the first stack element, for all | V | seen | seen |
| `point_any_kind` | `ufv_base_point_load` reads a vector as a point | V | no | seen |
| `vector_K_flattened` | a stack `K` of two axes comes back with one | V | seen | seen |
| `vector_no_check` | `ufv_coordinates_save` checks nothing | V | no | seen |
| `vector_reads_covector` | a covector's file is read as a vector | V | no | seen |
| *after reading:* `extra_none_with_K` | `masks=None` and a stack `K`: masks with one real slot on each edge | S | **no** | **no** |
| *after reading:* `extra_K_misfit` | `ufv_coordinates_save` takes `V` and `H` with different stacks `K` | V | **no** | **no** |

### Those that no test saw

`rng` is a `default_rng`, `f` a file name in a temporary folder, `x, m = ref.random_t3(rng)`.

    # old_file_refused_front. Right: the T3 (the comment in load: "old files say nothing"). The fault: ValueError
    np.savez(f, f0_0=x.supercores[0], f0_1=x.supercores[1], f1_0=m.data[0], f1_1=m.data[1], f2_0=np.array(x.shape))
    ut3.load(f)

    # stream_rewound_to_0. Right: x (saved_kind: "an open one is left where it was"). The fault: ValueError, np.load reads the header
    b = io.BytesIO(b'header'); b.seek(6); ut3.save(b, x, m); b.seek(6)
    ut3.load(b)

    # t3_rank0_repaired. Right: tucker ranks 2, 0, 3. The fault: 2, 1, 3
    x, m = ref.random_t3(rng, tucker_ranks=(2, 0, 3)); ut3.save(f, x, m)
    ut3.load(f)[1].tucker_ranks

    # extra_none_with_K. Right: every slot of the masks is real. The fault: one slot on each edge
    fr, fm = ref.random_frame(rng); v = ref.random_tangent(rng, fr, fm, K=(2,)); ut3.save(f, v, None)
    ut3.load(f)[1]

    # extra_K_misfit. Right: ValueError. The fault: the file is written
    w = ref.random_tangent(rng, fr, fm, K=(3,))
    ufv_coordinates_save(f, fr.supercores, (v.coordinates[0], w.coordinates[1]), fr.shape, fm.data)

The first matters most: it is a stated ability of `load`, and one small test holds it. The other two of the 30 are edges.

## 2. The reading

| File | Test | Its claim in one line | Marks |
|---|---|---|---|
| frontend | `test_round_trip` | `load(save(x, m)) = (x, m)`: class, mode sizes, widths, masks, numbers at the real slots; 7 classes, stacks `C`, `K`, both, one mode | H1 |
| | `test_no_masks` | `load(save(x, None)) = (x, all slots real)` | G4 |
| | `test_names_and_open_files` | the law holds for a name, a path, each with or without `.npz`, and an open file | G2 |
| | `test_name_that_a_folder_has` (expected failure) | the law holds for the name `run` where a folder `run` exists | L |
| | `test_use_jax` | arrays are numpy, or jax with `use_jax`; masks are numpy | |
| | `test_masks_that_do_not_fit` | a mask a slot too narrow, or masks of another stack: `ValueError`, and no file | A1 |
| | `test_masks_of_another_kind` | a frame's masks for a T3, and the reverse: `TypeError` | |
| | `test_vector_of_the_core_space_without_masks` | `None` there: `TypeError` | |
| | `test_what_is_not_a_uniform_object` | a ragged T3, a pair of arrays: `TypeError` | |
| | `test_file_of_a_ragged_object` | `load` of a ragged T3's file: `ValueError` that names the kind | |
| backend | `TestEachPair.test_round_trip` | `load(save(a)) = a` for the 7 pairs, stacks as above | H1, H2 |
| | `test_open_file` | the same with a file in memory | |
| | `test_use_jax` | as in the frontend | |
| | `test_load_refuses_a_file_of_another_kind` | each `load` refuses the files of the other six `save`s | C1 |
| | `test_save_refuses_parts_that_do_not_fit` | an array or mask with a mode too few, a mask with a slot or a stack element too few, a mode size too few: `ValueError` | G5 |
| | `TestUfvSaveAndLoad.test_round_trip` | `ufv_load(ufv_save(a)) = a` for 4 and for 6 arrays, no kind | |
| | `test_kind` | refused exactly when a kind is recorded, one is asked for, and they differ | |
| | `test_use_jax` | as above | D1 |

### The marks

**Several claims: 1.**
- A1. `test_masks_that_do_not_fit` claims the refusal and that nothing is written. The second is one line at the end, outside the subtests, and is worth having.

**A claim that a correct implementation could fail: none.** Nothing reads padding, bits or the wording of an error; the regular expressions ask only for the function's name or the kind.
The round trips do hold the padded widths to those that were saved. The masks have those widths, and the masks are part of what `load` returns, so I think that is right; the docstrings do not
say it in words.

**An input that cannot show the mistake: 1.**
- C1. For `ut3_load`, four of the six files (those of frames, points, vectors and covectors at a frame) raise a `ValueError` without the check too, when six or four arrays are unpacked into two. With
  the check removed only the two files of the core space fail. Those two do show it, so the test is sound; the four add nothing for that function. For `ufv_base_point_load` and
  `ufv_coordinates_load` all six show it.

**A bound or an identity that the test proves for itself: none.**

**A helper that had to be studied: 2.**
- H1. `assert_same`, in both files: the `moveaxis` that puts `K` before the mode axis, so that a mask over `(d,) + C + ...` broadcasts. The comment `K + (d,) + C + ...` is what makes it readable. The
  reference module's `coordinate_real_slots(..., K)` gives the slots over `K` directly, for what is at a frame.
- H2. `covector = functools.partial(functools.partial, covector=True)`: a `partial` of `partial`. Its comment says what it does, but `functools.partial(ut3_corewise_save, covector=True)` written out
  four times would need none.

**A claim made twice: 1.**
- D1. `TestUfvSaveAndLoad.test_use_jax`: the pairs for a frame, a point and coordinates only pass `use_jax` on to `ufv_load`, so `TestEachPair.test_use_jax` holds it already. A reason to keep it is that
  a red test then names `ufv_load`.

**Expected and not found: 6.**
- G1. A file that records no kind is read by `ut3.load` as a T3 (`old_file_refused_front`).
- G2. An open file whose object does not start at 0 (`stream_rewound_to_0`).
- G3. Rank 0 (`t3_rank0_repaired`).
- G4. `None` for the masks together with a stack `K` (`extra_none_with_K`): two options that meet.
- G5. The two arrays of a vector with different stacks `K` (`extra_K_misfit`). The library refuses it, for vectors at a frame and of the core space.
- G6. `load` reads the files of the classes that hold their masks, such as `UniformTuckerTensorTrain.save`, as its docstring says. It does today. Not worth a test if those classes are about to go.

### L. The expected failure, and the same error without an error message

`test_name_that_a_folder_has` fails for the reason beside it (`IsADirectoryError`). The cause is wider than a folder: `save('s')` writes `s.npz`, and `load('s')` first tries a file called `s`. If there is
one, saved through an open file or renamed, `load` returns **the old object**:

    ut3.save(D + '/s.npz', y, my); os.rename(D + '/s.npz', D + '/s')
    ut3.save(D + '/s', x, m)
    ut3.load(D + '/s')                    # y, not x

This breaks the sentence in `load_core_families` that "the name given to `save` loads". A silent wrong answer is the stronger case for the test. `saved_kind` and `load_core_families` both have the rule.

### Lines

| File | Helpers (functions, `setUp`, tables) | Tests |
|---|---|---|
| frontend | 39 | 91 |
| backend | 50 | 83 |

The faults, their witnesses and the runs: `plant.py`, `extra.py`, `witness.py`, `runs.txt`, `extra.txt` in the scratch folder `c29_check`.
