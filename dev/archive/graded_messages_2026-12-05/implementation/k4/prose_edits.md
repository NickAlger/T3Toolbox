# K4's texts: the refusals, the signatures, the public docstrings

**After part A's build review** (`../K4_partA_REVIEW_r1.md`, the orchestrator's rulings; `k4/steps/stepA5.py`): §2
gains the narrow rebuild rule and the helper's move to `backend/common.py` (after the `_rebuilt` fence, which stays as
`stepA2.py` builds it); §1's `prepare_batch` signature in blank-line groups of similar types, and `_require_packed`'s
continuation `#` under its comment.
**Revision 4** (after `../K4_DESIGN_REVIEW_r2.md`: S1, S2, M1 to M5; answered in `../K4_DESIGN_RESPONSE_r2.md`).
**Revision 3** (2026-12-02 night): §4 written in full, its blocks applied by `k4/prose4_apply.py` on the prototype
and on a pristine `git archive HEAD` copy, the module doctests of the six touched modules passing; the second reviewer's
P-1 to P-6 taken. Revision 2: decision 120 (O3 closed as designed; the frontend batch's `unpack()`). Revision 1: after
`../K4_DESIGN_REVIEW_r1.md` and decision 117 (O1, O2 yes). Revision 0: the K4 implementer, plan phase, 2026-12-02, on
`2b4965ae` (the library K3's `13439805`). Companion of `../K4_DESIGN_NOTE.md`.

**Everything is written in full:** §0 (every refusal, with its exact words), §1 (every signature as it will stand), §2
(`PackedVectors`), §3 (the frontend `LeastSquaresBatch`), §4 (every other text that changes, as `DOC` and `PAIR` blocks a
script reads; the texts before generated in `k4/prose4_before.md`), §5 (the uniform passage of the ways of asking for
entries). Every doctest was run on the prototype (`proto_edit.py`, `_r1`, `_r2`, `_r3`; `drafts/`); outputs pasted, not
written by hand. No text names a slice, a part or a design row.

The rule of exceptions (the sampling layer's, decision 85(c)): a wrong container is a `TypeError`; a wrong count, shape,
size or dtype a `ValueError`. A test's regex matches the words before the first `;`.

---

## 0. Every refusal K4 adds or changes

`<who>` is the function or method the user called, spelled `UniformTuckerTensorTrain.probe`, `UT3Tangent.probe_transpose`,
`t3toolbox.fitting.LeastSquaresBatch.data_metric`, `local_model`, `newton_cg`, ... `<name>` is the parameter (`ww`, `c`,
`scales`, `r`). `<noun>` is `this tensor` (a `UniformTuckerTensorTrain` method), `this tangent` (`UT3Tangent.probe`,
`apply`), `the frame` (the `UT3Tangent` transposes), `the batch` (`data_metric`). `<given>` is `a tuple (ragged)`, `a list
(ragged)`, `one bare array`, or `a <type name>`.

### `PackedVectors` (made directly, and whenever jax rebuilds one)

| row | condition | exception | words |
|---|---|---|---|
| P1 | `array` not an object with `shape`, `ndim` and `dtype` (numpy, jax, a tracer, a `jax.ShapeDtypeStruct` pass), or a tuple or a list | `TypeError` | `PackedVectors: array is one array (numpy or jax), (d,)+lead+(N,); got <given>` and, for a tuple or a list, `; to pack a tuple or a list of d arrays use PackedVectors.pack(vectors)` |
| P2 | `array.ndim < 2` | `ValueError` | `PackedVectors: array has shape (3,); it has at least the mode axis and the edge, (d,)+lead+(N,)` |
| P3 | `array.shape[0] == 0` | `ValueError` | `PackedVectors: array has shape (0, 6): no mode (d >= 1)` |
| P4 | `mode_sizes` not a tuple or a list (an array included: the sizes are static) | `TypeError` | `PackedVectors: mode_sizes is a tuple or a list of integers, (N_0, ..., N_(d-1)); got a ndarray` |
| P5 | an entry of `mode_sizes` not an integer, or a `bool` | `TypeError` | `PackedVectors: each entry of mode_sizes is an integer; got 4.0` |
| P6 | `len(mode_sizes) != d` | `ValueError` | `PackedVectors: mode_sizes has 2 sizes, where the array has d = 3 modes (shape (3, 7, 6))` |
| P7 | a size outside `[0, N]` | `ValueError` | `PackedVectors: mode size 2 is 7, outside [0, N] with N = 6 the width of the array` |

| P8 | `allclose(other)` / `corewise_equal(other)` with `other` not a `PackedVectors` | `TypeError` | `PackedVectors.allclose: other is a PackedVectors; got a tuple (ragged)` |
| P9 | `allclose(other)` of other mode sizes, or of arrays whose shapes differ but in `N` | `ValueError` | `PackedVectors.allclose: other has the mode sizes (4, 5, 5), where this has (4, 5, 6)` / `... other's array has shape (3, 8, 6) but its width, where this has (3, 7, 6)` (`corewise_equal` returns a Python `bool`, `False` on any mismatch, never raises: as `UniformTuckerTensorTrain.corewise_equal`) |

The order of the checks: P4, P5 (the sizes, read first so that they are normalized), P1, P2, P3, P6, P7.

### `PackedVectors.pack`

| row | condition | exception | words |
|---|---|---|---|
| K1 | `vectors` a `PackedVectors` | `TypeError` | `PackedVectors.pack: vectors is the ragged form, a tuple or a list of d arrays, one per mode; got a PackedVectors (packed already)` |
| K2 | `vectors` one array | `TypeError` | `PackedVectors.pack: vectors is the ragged form, a tuple or a list of d arrays, one per mode; got one array: wrap a packed array with its mode sizes, PackedVectors(array, mode_sizes)` |
| K3 | anything else that is not a tuple or a list | `TypeError` | `PackedVectors.pack: vectors is the ragged form, a tuple or a list of d arrays, one per mode; got a dict` |
| K4 | `order` not a tuple of nonnegative integers | `TypeError` / `ValueError` | `contractions._read_order`'s words with `PackedVectors.pack` as `what`: `PackedVectors.pack: order is the jet shape, a tuple of maximum orders, one per jet variable (() for none, (n,) for one), got 1.` |
| K5 | every refusal of `packing.pack_vectors` (a member not an array: `TypeError`; no mode, a member with too few axes, members that disagree before the edge, `N` below a width: `ValueError`; `N` not an integer: `TypeError`) | as `pack_vectors` | `pack_vectors`' words with its prefix `pack_vectors: ` replaced by `PackedVectors.pack: ` (the parameters have the same names), e.g. `PackedVectors.pack: N = 5 is below the width of vectors[2], 6 (N >= max(N_i): padding never cuts a mode)` |

### The uniform frontend methods (`UniformTuckerTensorTrain`, `UT3Tangent`)

For every parameter of the form of a per-mode object: `ww` of the twelve methods that take one, `c` of
`probe_corewise_transpose`, `probe_corewise_hessian` and `UT3Tangent.probe_transpose`, `scales` of
`unscale_coordinates`.

| row | condition | exception | words |
|---|---|---|---|
| U1 | a tuple or a list | `TypeError` | `<who>: <name> is a PackedVectors, the packed array with the mode sizes it was packed from; got a list (ragged); pack it once with PackedVectors.pack(<name>, N=<N>)`, with `, order=<order>` before the `)` when `<name>` is `ww` and the jet shape is not `()` |
| U2 | one bare array | `TypeError` | `<who>: <name> is a PackedVectors, the packed array with the mode sizes it was packed from; got one bare array; wrap a packed array with its mode sizes, PackedVectors(array, <shape>)` |
| U3 | anything else | `TypeError` | `<who>: <name> is a PackedVectors, the packed array with the mode sizes it was packed from; got a <type>; make it with PackedVectors.pack(<name>, N=<N>)` (as built since part A: with `, order=<order>` as in U1; noted by part R's closer) |
| U4 | `mode_sizes != shape` | `ValueError` | `<who>: <name> has the mode sizes (4, 5, 5), where <noun> has the shape (4, 5, 6); data of other widths are not data of <noun>` |
| U5 | `N` (the array's last axis) `!=` the object's `N` | `ValueError` | `<who>: <name> is packed to N = 8, where <noun> is padded to N = 6; repack it with PackedVectors.pack(<name>.unpack(), N=6)` |
| U7 | an object with no edge (`c` of `apply_corewise_transpose`, `entries_corewise_transpose`, the apply and entries Hessians, `UT3Tangent.apply_transpose`, `entries_transpose`) given as a `PackedVectors` | `TypeError` | `<who>: c is one array (it has no mode axis); got a PackedVectors; its .array is the packed array` |
| U6 | `scales` (`unscale_coordinates`) of a `PackedVectors` whose array is not `(d, N)` | `ValueError` | `UniformTuckerTensorTrain.unscale_coordinates: scales has shape (3, 7, 6); one scale per coordinate, packed (d, N)` |

The order of the checks in a method: its arguments' order (the sample, `c`, the directions of a Hessian; the fifth reviewer's Q2, step R6: the apply and entries Hessians read `c` before the directions, as the probe Hessian does).

The entries index (`entries`, `entries_corewise_transpose`, `entries_corewise_tangent`, `entries_corewise_hessian`,
`UT3Tangent.entries`, `UT3Tangent.entries_transpose`):

| row | condition | exception | words |
|---|---|---|---|
| I1 | a tuple or a list (numpy's multi-index; `(True, 0, 1)` among them) | `TypeError` | `<who>: index is one integer array of shape (d,)+W on the uniform layer; got a tuple (ragged); pack numpy's multi-index (a tuple of d integer arrays) with t3toolbox.backend.packing.pack_index(index)` |
| I2 | a `PackedVectors` | `TypeError` | `<who>: index is one integer array of shape (d,)+W on the uniform layer; got a PackedVectors (an index has no edge: it is one bare integer array); pack numpy's multi-index ...` (as I1) |
| I3 | anything else that is not an array | `TypeError` | as I1, `got a <type>` |
| -- | an array of the wrong `d`, a non-integer or bool dtype, a value out of range | unchanged | the engine's (`_uniform_index`, `sampling_variables.py:1614`; its `d` check `:2104-2107`), as today |

### The frontend batch, `t3toolbox.fitting.LeastSquaresBatch`

| row | condition | exception | words |
|---|---|---|---|
| B0 | the kind or the order (the backend's checks, by one private reader shared with the backend class) | as today | the backend's words with `t3toolbox.fitting.LeastSquaresBatch` in place of `LeastSquaresBatch`, e.g. `t3toolbox.fitting.LeastSquaresBatch: unknown kind 'probes'; expected one of ('probe', 'apply', 'entries')` |
| B1 | a per-mode member (the sample of probe and apply; a probe `y` or full weight) neither a tuple, a list nor a `PackedVectors` | `TypeError` | `t3toolbox.fitting.LeastSquaresBatch: the <field> of the <kind> kind is a tuple or a list of d arrays (ragged) or a PackedVectors (packed: PackedVectors.pack(<name>), or batch.pack() for the whole batch); got one bare array` (`<field>`: `sample`, `data y`, `full weight`) |
| B2 | the entries index neither a tuple, a list nor one array (a `PackedVectors` included) | `TypeError` | `t3toolbox.fitting.LeastSquaresBatch: the index of the entries kind is a tuple or a list of d integer arrays (ragged, numpy's multi-index) or one integer array of shape (d,)+W (packed); got a PackedVectors` |
| B3 | an object with no mode axis (apply's and entries' `y` and full weight, the block weight, the scale, the drawn indices) given as a tuple, a list or a `PackedVectors` | `TypeError` | `t3toolbox.fitting.LeastSquaresBatch: the <field> of the <kind> kind is one array (it has no mode axis, so no forms); got a tuple (ragged)` |
| B4 | per-mode members in two forms | `TypeError` | `t3toolbox.fitting.LeastSquaresBatch: the per-mode members of a batch are in one form; got the sample ragged, the data y packed` |
| B5 | packed members of different mode sizes | `ValueError` | `t3toolbox.fitting.LeastSquaresBatch: the data y has the mode sizes (4, 5, 5), where the sample has (4, 5, 6)` |
| B6 | packed members of different `N` | `ValueError` | `t3toolbox.fitting.LeastSquaresBatch: the data y is packed to N = 8, where the sample is packed to N = 6` |
| B7 | `pack` on a packed batch | `TypeError` | `t3toolbox.fitting.LeastSquaresBatch.pack: this batch is packed already` |
| B7u | `unpack` on a ragged batch | `TypeError` | `t3toolbox.fitting.LeastSquaresBatch.unpack: this batch is ragged already` |
| B7n | `pack` or `unpack` on a batch with no per-mode member (no sample; for probe no `y` or full weight either: a batch made for `data_metric` alone) | `ValueError` | `t3toolbox.fitting.LeastSquaresBatch.pack: this batch has no per-mode member (no sample): there is nothing to pack` (`unpack`: `... nothing to unpack`) |
| B8 | `pack`: every refusal of `uniform_fitting.pack_batch` (ragged members of different mode sizes or counts; a probe object whose modes differ before the edge; `N` below a mode size) and of the packers it calls | as `pack_batch` | `pack_batch`'s words with `pack_batch: ` replaced by `t3toolbox.fitting.LeastSquaresBatch.pack: `, e.g. `t3toolbox.fitting.LeastSquaresBatch.pack: y (mode 1) has the mode size 6, where the sample has 5; packed, the widths could not be told apart from valid data` |
| B9 | `data_metric(r)` on a packed probe batch, `r` not a `PackedVectors` | `TypeError` | U1 to U3 with `<who>` `t3toolbox.fitting.LeastSquaresBatch.data_metric`, `<name>` `r`, `<noun>` `the batch` |
| B10 | `data_metric(r)` on a packed probe batch, `r` of other mode sizes or `N` | `ValueError` | U4, U5 likewise |
| B11 | `data_metric(r)` on a ragged batch, or of the apply or entries kind, with `r` a `PackedVectors` | `TypeError` | `t3toolbox.fitting.LeastSquaresBatch.data_metric: r is in the form of the batch (ragged: a tuple or a list of d arrays; apply and entries: one array); got a PackedVectors (its .unpack() is the ragged form)` (the clause in parentheses after `batch` is the one of the batch's kind and form) |
| B12 | `check(shape, ...)` on a packed batch whose mode sizes are not `shape` | `ValueError` | `t3toolbox.fitting.LeastSquaresBatch.check: the batch has the mode sizes (4, 5, 6), where shape is (4, 5, 7)` |
| -- | `check` otherwise | unchanged | the backend `check`'s, on the ragged members (a packed batch is unpacked with its mode sizes first) |
| B13 | `==` | `TypeError` | `t3toolbox.fitting.LeastSquaresBatch: == is not defined on array-carrying records; compare the fields you mean` (and `hash` raises, `__hash__ = None`) |

### Where a batch enters the frontend (`prepare_batch`: `local_model`, the four optimizers, `newton_cg`'s `val_batch`, a user's draw)

`<what>` is `the batch`, `the validation batch` or `the batch a draw returned`; `<who>` is `local_model`, `newton_cg`,
`mc_sgd`, `adam`, `gradient_descent`.

| row | condition | exception | words |
|---|---|---|---|
| E1 | a backend `LeastSquaresBatch` | `TypeError` | `<who>: <what> is a t3toolbox.backend.fitting.LeastSquaresBatch, the backend's; the frontend takes a t3toolbox.fitting.LeastSquaresBatch, made with the same arguments (a packed per-mode member wrapped with its mode sizes, PackedVectors(array, mode_sizes)), and hands the backend its .data` |
| E2 | a uniform point, a ragged batch | `TypeError` | `<who>: a UniformTuckerTensorTrain takes a packed batch; <what> is ragged: pack it once with batch.pack(N=<N>)` |
| E3 | a uniform point, a packed batch of other mode sizes | `ValueError` | `<who>: <what> has the mode sizes (4, 5, 5), where the point has the shape (4, 5, 6)` |
| E4 | a uniform point, a packed batch of another `N` | `ValueError` | `<who>: <what> is packed to N = 8, where the point is padded to N = 6; pack its ragged form with batch.pack(N=6)` |
| E5 | a ragged point, a packed batch | `TypeError` | `<who>: a TuckerTensorTrain takes a ragged batch; <what> is packed (for a UniformTuckerTensorTrain): batch.unpack() is the ragged batch` |
| -- | a ragged point, a ragged batch | unchanged | the batch's `check` (as today); a validation or drawn batch of another kind or order: `_same_kind_and_order`'s `ValueError`, as today |

### The translation of the 2026.5.0 call form (an old packed sample on a uniform start)

| row | condition | exception | words |
|---|---|---|---|
| T1 | an old packed sample (input jets one array; either array of `(ww, pp)`; a packed `val_sample`; a packed array an old draw returns) whose last axis is not the uniform point's `N` | `ValueError` | `<who>: the old call form's packed sample has the width 8, where the uniform point is padded to N = 6` (`<who>` the optimizer: `newton_cg`, ...; measured on the prototype) |
| T2 | the old call form on a ragged start (`TuckerTensorTrain`) given a packed sample | `TypeError` | `<who>: the old call form takes a ragged sample on a TuckerTensorTrain, a tuple or a list of d arrays; got one array (packed)` (measured on the prototype; it replaces the frontend batch's B1, which named a batch the user never built). **O5:** the ending says what was given: `got a PackedVectors (its .unpack() is the ragged form)`, `got a dict` (before part R's closer: `got one array (packed)` for anything not a tuple or a list) |
| T3 (O5) | the old call form on a uniform start given a sample array (input jets; either array of `(ww, pp)`) that is neither a tuple, a list nor an array | `TypeError` | `<who>: the old call form takes a sample on a UniformTuckerTensorTrain as a tuple or a list of d arrays, or one packed array; got a PackedVectors (its .unpack() is the ragged form)` (before: `IndexError: tuple index out of range`, part R's T1 reading the width of a 0-d shape) |
| T4 (O5) | the old call form's probe data (plain or derivative kinds, either start; `val_data`; an old draw's) neither a tuple, a list nor an array | `TypeError` | `<who>: the old call form takes the probe data as a tuple or a list of d arrays, or one packed array; got a PackedVectors (its .unpack() is the ragged form)` (before: `unpack_vectors: packed is one array whose first axis is the mode; got a PackedVectors`) |

**The order (the fifth reviewer's Q1, step R6):** on a uniform start the old form's batch and validation batch are checked with the batch's checker (its words, as before part R) before they are packed at `x0.N`, so a malformed old-form call never meets `pack`'s or E3's words. An old packed sample of the point's `N` is unpacked with the point's `shape` and runs, with the numbers of 2026.5.0 (the engine refused another width in 2026.5.0 and before K4, with its own words; T1 keeps the refusal, in the translation's words, before any work).

### The ragged layer given a PackedVectors (O5)

Part R's closer, 2026-12-03 (the note's O5, extended to the ragged `c` by F9; decision 133; `k4/steps/stepR5.py`).
Where the ragged layer wants a per-mode object in its ragged form, a tuple or a list of `d` arrays, a `PackedVectors`
is told its own `.unpack()` in place of `packing.unpack_vectors(packed, mode_sizes)`, in B11's words for the same
case. The backend writes it from the type's name (`packing._ragged_refusal_end`; the backend does not import the
frontend). Every other form (one bare array, a dict, a generator, `None`) keeps its words: the `unpack_vectors`
clause, then `got <given>`. The rows' exception is the layer's rule (a wrong container: `TypeError`).

| row | condition | exception | words |
|---|---|---|---|
| O5a | the sample `ww` of a ragged method (`TuckerTensorTrain`'s probe and apply methods, the transposes, tangents and Hessians included; `T3Tangent.probe`, `apply`, their transposes; `packing.check_vectors`) given as a `PackedVectors` | `TypeError` | `vectors must be a tuple or a list of 3 arrays, one per mode, the i-th of shape W+(Ni,) (the ragged form: check before packing, since a packed array has lost the widths N_i); got a PackedVectors (its .unpack() is the ragged form)` (`d` for the count where no tensor gives it: the ambient transposes) |
| O5b | the probe `c` of the ragged ambient transpose (`TuckerTensorTrain.probe_ambient_transpose`; `probing.t3_probe_ambient_transpose`), and the `ww` of the backend's dense functions | `TypeError` | `t3_probe_ambient_transpose: c is a tuple or a list of d arrays, one per mode; got a PackedVectors (its .unpack() is the ragged form)` |
| O5c | the probe `c` of a ragged corewise transpose or Hessian (`TuckerTensorTrain.probe_corewise_transpose`, `probe_corewise_hessian`, `T3Tangent.probe_transpose`; the engine's held `Jp`, `r`, or any held variable of the type of `z`) | `TypeError` | `sampling_variables: on a ragged frame the held Jp (the c of a transpose, the r of a Hessian) is a tuple or a list of 3 arrays, one per mode; got a PackedVectors (its .unpack() is the ragged form)` (`r` for a Hessian). Before: the corewise transpose raised `'PackedVectors' object is not subscriptable`, the Hessian `ValueError: sampling_variables: the held r must be a tuple of 3; got PackedVectors`. A dict held there is now the same `TypeError` (`...; for one packed array use packing.unpack_vectors(packed, mode_sizes); got a dict`; before: `KeyError: 0` for the transpose, the `ValueError` above for the Hessian) |
| O5d | a probe object of a ragged fit's batch, read by the backend batch's `check` or the data checkers (`y`, the full weight), and the engine's input jets, `y` and full weight on a ragged frame | `TypeError` | `the data y of the probe kind is a tuple or a list of d arrays, one per mode (the ragged form: check before packing, since a packed array has lost the widths N_i); got a PackedVectors (its .unpack() is the ragged form)`; the engine's: `sampling_variables: on a ragged frame y of the probe kind is a tuple or a list of d arrays, one per mode; got a PackedVectors (its .unpack() is the ragged form)` |

The order of the checks: unchanged but for the engine's held per-mode variables, whose container is now read on entry
on a ragged frame, after the sample, `y` and the full weight (before: after the stacks and the data, in `_check_held`).
A held one array keeps its words; it meets them before a shape error of another argument where it met that error
first before. On the frontend a `PackedVectors` reaches the ragged layer's rows only through a ragged method or the
backend: a frontend batch with a `PackedVectors` member is packed (B4 for mixed forms, E5 on a ragged point), and the
old call form on a ragged start refuses a packed sample with T2.

### Unchanged, measured (for the record of what a user meets)

- `x.entries(pv)` on the ragged layer: `TypeError` naming `tuple(index)`, `got a PackedVectors` (an index has no
  edge; `.unpack()` is not its fix; O5 leaves it).
- `x.unscale_coordinates(pv)` (ragged): `ValueError: scales must be a tuple or a list with one array per mode ...; got
  a PackedVectors` (a wrong container as a `ValueError`: `check_coordinate_scales`, K6's helper; note §9).

---

## 1. Every signature K4 writes or changes, as it will stand

No alias; the exact type written out; `typ.Any` nowhere K4 writes. `uniform_manifold.py` has
`from __future__ import annotations`, so `ut3.PackedVectors` is written there; `uniform_tucker_tensor_train.py`
writes `PackedVectors` (defined above its first user) and `'PackedVectors'` in its own methods.

**As built (part R, the builder's R-D5; noted by part R's closer):** the three entries-index lines below that pass 120
columns (`index: NDArray, # index^d, shape=(d,)+W, ...: one array`) are built with the comment continued on a
`#   one array` line; `probe_corewise_tangent`'s return comment is likewise continued (`mode_sizes =` / `#   self.shape`);
`prepare_batch`'s return line stays as part A built it (the line here would pass 120 columns). The words are these.

### `t3toolbox/uniform_tucker_tensor_train.py`

```python
@dataclass(frozen=True, eq=False)   # eq=False -> the ExplicitEquality mixin stands
class PackedVectors(common.ExplicitEquality):
    array:       NDArray            # (d,)+lead+(N,), ndim >= 2: the packed object; a jax pytree leaf
    mode_sizes:  Tuple[int, ...]    # len=d, (N_0, ..., N_(d-1)), each 0 <= N_i <= N: the real widths; static (aux)

    def __post_init__(self) -> None:
    def validate(self) -> None:
    @property
    def d(self) -> int:                            # the number of modes (ruled, decision 117)
    @property
    def N(self) -> int:                            # the packed width (ruled, decision 117)
    def __repr__(self) -> str:

    @classmethod
    def pack(
            cls,
            vectors:  Sequence[NDArray],           # len=d, elm_shape=F_in_i+lead+(Ni,): lead agrees across the modes
            N:        Optional[int] = None,        # the packed width; None = max(Ni); a uniform tensor's N to match it
            order:    Tuple[int, ...] = (),        # the jet shape of input jets: len(order) leading jet axes, whose
                                                   #   sizes may differ by mode; () for anything else
    ) -> 'PackedVectors':                          # (d,)+F_in+lead+(N,), the edge zero-padded; mode_sizes the Ni

    def unpack(self) -> Tuple[NDArray, ...]:      # len=d, elm_shape=lead+(Ni,): the padding cut off

    def allclose(                                  # (ruled, decision 117)
            self,
            other:  'PackedVectors',
            rtol:   Optional[float] = None,        # None: the ambient jax-aware default (safety.comparison_rtol)
            atol:   Optional[float] = None,        # None: 0.0
    ) -> NDArray:                                  # bool, shape=(): one verdict for the whole object, its stacks
                                                   #   included (a norm-relative test over the real slots); numpy or
                                                   #   jax, traceable; the padding and N not read; other sizes raise
    def corewise_equal(                            # (ruled, decision 117)
            self,
            other:  'PackedVectors',
    ) -> bool:                                     # the same mode sizes and bitwise-equal arrays (padding included)


def _require_packed(
        value:  typ.Union[PackedVectors, typ.Sequence[NDArray], NDArray],   # what was given; anything is refused but
                                                                            #   a PackedVectors

        name:   str,                        # its parameter: 'ww', 'c', 'scales', 'r'
        who:    str,                        # the method: 'UniformTuckerTensorTrain.probe'
        noun:   str,                        # 'this tensor' | 'this tangent' | 'the frame' | 'the batch'
        shape:  Tuple[int, ...],            # the object's mode sizes
        N:      int,                        # the object's padded width
        order:  Tuple[int, ...] = (),       # input jets: their jet shape, for the fix the message names
) -> NDArray:                               # value.array

def _require_index_array(
        index:  typ.Union[NDArray, typ.Sequence[typ.Union[NDArray, numbers.Integral, typ.Sequence]], PackedVectors],
        who:    str,                        # the method
) -> NDArray:                               # the index as given: (d,)+W (its d, dtype and range are the engine's)
```

(`value: typ.Union[...]` of `_require_packed`: the refuser reads any object; the annotation states the forms it names.
Its parameter is the one `typ.Any` candidate K4 writes; written out as above, it is not one.)

The methods (only the lines that change; the other parameters as today):

```python
    def unscale_coordinates(
            self:    'UniformTuckerTensorTrain',
            scales:  'PackedVectors',       # (d, N), mode_sizes = self.shape: as given to rescale_coordinates, packed
    ) -> 'UniformTuckerTensorTrain':        # same structure and masks: the Tucker supercore's last axis scaled

    def entries(
            self,
            index:             NDArray,                    # index^d, shape=(d,)+W, an integer dtype (not bool): one array
    ) -> NDArray:                                          # z: ℝ, shape=W+C

    def apply(
            self,
            ww:                'PackedVectors',            # input jets: P_in_i⊗V_i, (d,)+F_in+W+(N,), mode_sizes =
                                                           #   self.shape
            order:             Tuple[int, ...] = (),       # the jet shape; F=tuple(n+1 for n in order)
    ) -> NDArray:                                          # z: P, shape=F+W+C

    def probe(
            self,
            ww:                'PackedVectors',            # input jets: P_in_i⊗V_i, (d,)+F_in+W+(N,), mode_sizes =
                                                           #   self.shape
            order:             Tuple[int, ...] = (),       # the jet shape; F=tuple(n+1 for n in order)
    ) -> 'PackedVectors':                                  # z: P⊗V_i*, (d,)+F+W+C+(N,), mode_sizes = self.shape

    def apply_corewise_transpose(
            self,
            ww:                'PackedVectors',            # input jets: P_in_i⊗V_i, (d,)+F_in+W+(N,), mode_sizes =
                                                           #   self.shape
            c:                 NDArray,                    # P*, shape=F+W+[K]+C
            ...                                            # order, sum_over_samples, the return: as today

    def entries_corewise_transpose(
            self,
            index:             NDArray,                    # index^d, shape=(d,)+W, an integer dtype (not bool): one array
            c:                 NDArray,                    # ℝ, shape=W+[K]+C
            ...

    def probe_corewise_transpose(
            self,
            ww:                'PackedVectors',            # input jets: P_in_i⊗V_i, (d,)+F_in+W+(N,), mode_sizes =
                                                           #   self.shape
            c:                 'PackedVectors',            # P*⊗V_i, (d,)+F+W+[K]+C+(N,), mode_sizes = self.shape
            ...

    def probe_corewise_tangent(
            self,
            ww:                'PackedVectors',            # input jets: P_in_i⊗V_i, (d,)+F_in+W+(N,), mode_sizes =
                                                           #   self.shape
            core_directions:   Tuple[NDArray, NDArray],    # as today
            order:             Tuple[int, ...] = (),       # as today
    ) -> 'PackedVectors':                                  # J x_dot: P⊗V_i*, (d,)+F+W+K+C+(N,), mode_sizes = self.shape

    def probe_corewise_hessian(
            self,
            ww:                'PackedVectors',            # input jets: P_in_i⊗V_i, (d,)+F_in+W+(N,), mode_sizes =
                                                           #   self.shape
            c:                 'PackedVectors',            # P*⊗V_i, (d,)+F+W+C+(N,), mode_sizes = self.shape
            ...

    def apply_corewise_tangent(self, ww: 'PackedVectors', ...)     # ww's line as in apply; the rest as today
    def apply_corewise_hessian(self, ww: 'PackedVectors', ...)     # likewise
    def entries_corewise_tangent(self, index: NDArray, ...)        # index's line as in entries
    def entries_corewise_hessian(self, index: NDArray, ...)        # likewise
```

### `t3toolbox/uniform_manifold.py` (`UT3Tangent`)

```python
    def probe(
            self,
            ww:                ut3.PackedVectors,          # input jets: P_in_i⊗V_i, (d,)+F_in+W+(N,), mode_sizes =
                                                           #   self.shape
            order:             typ.Tuple[int, ...] = (),   # the jet shape; F=tuple(n+1 for n in order)
    ) -> ut3.PackedVectors:                                # Jp: P⊗V_i*, (d,)+F+W+K+C+(N,), mode_sizes = self.shape

    def apply(
            self,
            ww:                ut3.PackedVectors,          # input jets: as in probe
            order:             typ.Tuple[int, ...] = (),
    ) -> NDArray:                                          # Jp: P, shape=F+W+K+C

    def entries(
            self,
            index:             NDArray,                    # index^d, shape=(d,)+W, an integer dtype (not bool): one array
    ) -> NDArray:                                          # Jp: ℝ, shape=W+K+C

    @staticmethod
    def probe_transpose(
            frame:             ubv.UT3Frame,               # the orthogonal frame the tangent attaches at
            ww:                ut3.PackedVectors,          # input jets: P_in_i⊗V_i, (d,)+F_in+W+(N,), mode_sizes =
                                                           #   frame.shape
            c:                 ut3.PackedVectors,          # P*⊗V_i, (d,)+F+W+[K]+C+(N,), mode_sizes = frame.shape
            ...                                            # order, sum_over_samples, the return: as today

    @staticmethod
    def apply_transpose(frame, ww: ut3.PackedVectors, c: NDArray, ...)   # ww's line as in probe_transpose
    @staticmethod
    def entries_transpose(frame, index: NDArray, c: NDArray, ...)        # index's line as in entries
```

### `t3toolbox/fitting.py`

```python
@dataclass(frozen=True, eq=False, init=False)
class LeastSquaresBatch:
    kind:             str                                  # 'probe' | 'apply' | 'entries'; static (aux_data)
    order:            typ.Tuple[int, ...]                  # the jet shape, Python ints; entries (); static
    sample:           typ.Union[                           # ragged: input jets ww, len=d, F_in_i+W+(Ni,); or the index,
                          typ.Sequence[typ.Union[          #   len=d, W (a member an array, an integer or a nested
                              NDArray,                     #   list). Packed: the input jets a PackedVectors
                              numbers.Integral,            #   (d,)+F_in+W+(N,); the index one array (d,)+W
                              typ.Sequence]],
                          ut3.PackedVectors,
                          NDArray,
                      ]
    y:                typ.Optional[typ.Union[              # Y*: probe len=d, F+W+C+(Ni,), or a PackedVectors
                          typ.Sequence[NDArray],           #   (d,)+F+W+C+(N,); apply F+W+C; entries W+C (a number:
                          ut3.PackedVectors,               #   0-d)
                          NDArray,
                          numbers.Number]] = None
    block_weight:     typ.Optional[typ.Union[NDArray, float]] = None   # probe (d,)+F, apply F, entries (); None = ones
    full_weight:      typ.Optional[typ.Union[                          # z's shape, W and C axes 1 or full, in y's form
                          typ.Sequence[NDArray],                       #   (a PackedVectors when packed); None = ones
                          ut3.PackedVectors,
                          NDArray,
                          numbers.Number]] = None
    minibatch_scale:  typ.Optional[typ.Union[float, NDArray]] = None   # gamma: n / b on a drawn batch; None = 1
    drawn_indices:    typ.Optional[NDArray] = None                     # int, (batch_size,): the draw, flat over W

    def __init__(
            self,
            kind:             str,                               # 'probe' | 'apply' | 'entries'
            order:            typ.Tuple[int, ...],               # a tuple of nonnegative ints; entries: ()
            sample:           typ.Union[typ.Sequence[typ.Union[NDArray, numbers.Integral, typ.Sequence]],
                                        ut3.PackedVectors, NDArray],
            y:                typ.Optional[typ.Union[typ.Sequence[NDArray], ut3.PackedVectors, NDArray,
                                                     numbers.Number]] = None,
            *,
            block_weight:     typ.Optional[typ.Union[NDArray, float]] = None,
            full_weight:      typ.Optional[typ.Union[typ.Sequence[NDArray], ut3.PackedVectors, NDArray,
                                                     numbers.Number]] = None,
            minibatch_scale:  typ.Optional[typ.Union[float, NDArray]] = None,
            drawn_indices:    typ.Optional[NDArray] = None,
    ) -> None:

    @property
    def data(self) -> 't3toolbox.backend.fitting.LeastSquaresBatch':   # the same fields, a PackedVectors as .array

    def pack(
            self,
            N:  typ.Optional[int] = None,                # the packed width; None = the largest mode size
    ) -> 'LeastSquaresBatch':                            # the same batch packed: PackedVectors, an index (d,)+W

    def unpack(
            self,
    ) -> 'LeastSquaresBatch':                            # the same batch ragged: tuples of d arrays of the real widths,
                                                         #   an index numpy's multi-index (a tuple of d arrays)

    def take(
            self,
            indices:  NDArray,                           # int, (b,): flat positions over W; len(indices) static
    ) -> 'LeastSquaresBatch':                            # the drawn batch, in this batch's form, W flattened to (b,)

    def data_metric(
            self,
            r:  typ.Union[typ.Sequence[NDArray], ut3.PackedVectors, NDArray],   # Y*, of the type of z, in the form
                                                                                #   of this batch
    ) -> typ.Union[typ.Tuple[NDArray, ...], ut3.PackedVectors, NDArray]:        # M r: Y, in r's form

    def check(
            self,
            shape:        typ.Sequence[int],             # the mode sizes (N0, ..., N(d-1))
            stack_shape:  typ.Tuple[int, ...] = (),      # C, the model's stack of base points; () unstacked
    ) -> None:

    @property
    def n_measurements(self) -> int:                     # |W|, the number of samples

    def __repr__(self) -> str:


def prepare_batch(
        batch:  typ.Optional[typ.Union[LeastSquaresBatch, object]],   # the frontend batch, or a batch of a user's
                                                                      #   own type (passed through unread); None

        x:      typ.Union[t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain],   # its shape; uniform: its width N

        who:    str,                         # the entry, for the messages: 'local_model', 'newton_cg', ...
        what:   str = 'the batch',           # 'the validation batch' | 'the batch a draw returned'
        check:  bool = True,                 # False: a ragged batch is not checked (a draw's, every step)
) -> typ.Optional[typ.Union['t3toolbox.backend.fitting.LeastSquaresBatch', object]]:          # what the backend takes: the batch's .data
```

`LocalModel`: `batch` (returns `typ.Union[LeastSquaresBatch, object]`: the frontend batch, or a user's batch as the
backend model holds it), `residual` and `jacobian` (the return comment: `Y*, of the type of z: a PackedVectors for the
probe kind on a uniform point`); no signature of a public method changes but the return comments. The backend
`LeastSquaresBatch` gains `__repr__` (and the private `_read_kind_and_order(kind, order, who)`, both classes' reader).

### `t3toolbox/optimizers.py`

`_setup(geometry, batch, x0, who)` and `_frontend_draw(draw, batch, x0, who)` gain `who`; `_old_draw(draw, kind, shape,
order, weight, scale, who, stack_shape=(), N=None)` gains `N` (pack each drawn batch for a uniform start). Private.

---

## 2. `PackedVectors`: the texts in full

The class (its docstring, run on the prototype: `drafts/doc_packed_vectors.txt`; the doctest passes):

```python
@dataclass(frozen=True, eq=False)   # eq=False -> the ExplicitEquality mixin stands
class PackedVectors(common.ExplicitEquality):
    """A per-mode object of the uniform layer: one packed array, and the mode sizes it was packed from.

    The uniform layer holds a per-mode object (``d`` vectors, one per mode, of mode ``i``'s size ``N_i``) as one array
    whose first axis is the mode and whose last axis, the edge, is padded to one width ``N``. A zero of the padding
    cannot be told apart from a zero of the data, so the widths are carried beside the array, as a
    :py:class:`UniformTuckerTensorTrain` carries its ``shape`` beside its supercores. This is the form every per-mode
    object takes on the uniform frontend: the input jets ``ww`` of ``probe`` and ``apply``, what ``probe`` returns, the
    ``c`` of the probe transposes and Hessians, the probe kind's data and full weight in a packed
    :py:class:`~t3toolbox.fitting.LeastSquaresBatch`, and the scales of
    :py:meth:`UniformTuckerTensorTrain.unscale_coordinates`. (Apply's and entries' data, the entries index and a block
    weight have no edge, and stay one bare array.)

    - ``array``: ``(d,) + lead + (N,)``, at least two axes, the mode axis and the edge; ``lead`` is whatever the object
      has between them (the jet axes, the sample stack ``W``, ...). A jax pytree leaf.
    - ``mode_sizes``: ``(N_0, ..., N_(d-1))``, each ``0 <= N_i <= N``, Python ints: the real width of each mode.
      Static (jax ``aux_data``): two objects of the same sizes are one compilation key.

    Make one from the ragged form with :py:meth:`pack`, read it back with :py:meth:`unpack`. Every uniform method
    compares ``mode_sizes`` with its tensor's ``shape`` and the width ``N`` with its tensor's ``N``, so data of other
    widths are refused where they enter. There is no arithmetic on the class: compute on ``.array`` and wrap the result
    with ``dataclasses.replace(v, array=new)``, which keeps the mode sizes. The padding is not checked: it may hold
    any finite value, which the uniform functions do not let reach a real entry (a non-finite value there is not
    guarded against); every ``PackedVectors`` the library returns has zeros there.

    The structure is checked when the object is made, and when jax rebuilds it: ``array`` is read by its ``shape``, so
    jax's abstract values pass (``jax.eval_shape``, lowering with ``jax.ShapeDtypeStruct`` arguments). ``jax.vmap``
    over the mode axis is not supported, and not always refused (its first axis is the modes); stack samples on ``W``
    instead. A per-leaf ``in_axes`` (``in_axes=(PackedVectors(1, sizes),)``) is refused by the structure check (an
    integer is not an array); ``in_axes=1`` for the whole object maps the same axis.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox as t3t
    >>> from t3toolbox import PackedVectors
    >>> np.random.seed(0)
    >>> x = t3t.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> ux = t3t.UniformTuckerTensorTrain.from_t3(x)
    >>> ww = [np.random.randn(7, N) for N in x.shape]                  # the ragged form: W = (7,)
    >>> ww_p = PackedVectors.pack(ww)                                  # once
    >>> print(ww_p.array.shape, ww_p.mode_sizes)
    (3, 7, 6) (4, 5, 6)
    >>> z = ux.probe(ww_p)                                             # a PackedVectors, mode sizes ux.shape
    >>> print(type(z).__name__, z.array.shape, z.mode_sizes)
    PackedVectors (3, 7, 6) (4, 5, 6)
    >>> print(all(bool(np.allclose(a, b)) for a, b in zip(z.unpack(), x.probe(ww))))      # the ragged probe
    True

    Compute on the array and wrap the result, keeping the mode sizes:

    >>> import dataclasses
    >>> doubled = dataclasses.replace(z, array=2.0 * z.array)
    >>> print(doubled.mode_sizes, bool(np.allclose(doubled.unpack()[1], 2.0 * x.probe(ww)[1])))
    (4, 5, 6) True

    Data of other widths are refused where they enter, by their mode sizes:

    >>> ux.probe(PackedVectors.pack([np.random.randn(7, N) for N in (4, 5, 5)]))   # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: UniformTuckerTensorTrain.probe: ww has the mode sizes (4, 5, 5), where this tensor ...
    """
```

`validate`:

```python
    def validate(self) -> None:
        """Check the structure: ``array`` one array with at least the mode axis and the edge and at least one mode,
        ``mode_sizes`` one size per mode, each in ``[0, N]``. A ``TypeError`` for a wrong container, a ``ValueError``
        for a wrong count or size. Run when the object is made, and when jax rebuilds it."""
```

`d`, `N` (ruled, decision 117): `"""The number of modes, the array's first axis."""`; `"""The packed width, the array's last
axis (N >= max(mode_sizes)); a uniform method takes a PackedVectors of its own N."""`

`__repr__` (structure, never the values; it never raises): `PackedVectors(mode_sizes=(4, 5, 6), N=6, array of shape
(3, 7, 6), float64)`.

`pack`:

```python
        """Pack a ragged per-mode object: its ``d`` arrays, each mode's edge padded with zeros to ``N``, stacked on a
        new first axis, with the widths ``N_i`` kept as ``mode_sizes``.

        ``N`` is the width to pad to: ``max(N_i)`` by default; pass a uniform tensor's ``N`` to sample it when it is
        padded wider than its largest mode (``UniformTuckerTensorTrain.from_t3(x, N=...)``). ``order`` is the jet shape
        of input jets whose jet sizes differ by mode (a line in one mode, a point in another): their ``len(order)``
        leading axes are brought to the largest size with zero coefficients, the same polynomial. Every other object
        (input jets of one jet size, data, a full weight, a residual, scales) is packed with ``order=()``, whatever its
        jets: its arrays agree in everything but the edge.

        The packing is :py:func:`t3toolbox.backend.packing.pack_vectors`, whose refusals it shares, in its own words (a
        member that is not an array, members that disagree before the edge, an ``N`` below a width); the widths are
        read after it has checked the members. A new array; numpy, or jax if a member is a jax array.

        Raises a ``TypeError`` for anything but a tuple or a list (an array: wrap a packed array with its mode sizes,
        ``PackedVectors(array, mode_sizes)``) and for an ``order`` that is not a tuple of integers.

        >>> import numpy as np
        >>> from t3toolbox import PackedVectors
        >>> y = [np.ones((3, 4)), np.ones((3, 5))]                       # W = (3,), widths 4 and 5
        >>> print(PackedVectors.pack(y))
        PackedVectors(mode_sizes=(4, 5), N=5, array of shape (2, 3, 5), float64)
        >>> print(PackedVectors.pack(y, N=8).array.shape)                # to a tensor's N
        (2, 3, 8)
        >>> line, still = np.ones((2, 3, 4)), np.ones((1, 3, 5))         # input jets: jet sizes 2 and 1, order (1,)
        >>> print(PackedVectors.pack([line, still], order=(1,)).array.shape)
        (2, 2, 3, 5)
        """
```

`unpack`:

```python
        """The ragged form: ``array[i, ..., :N_i]`` for each mode (:py:func:`t3toolbox.backend.packing.unpack_vectors`
        with ``mode_sizes``), the padding cut off and not read. On numpy, views of ``array`` (copy one before writing
        into it). Input jets packed with jet sizes that differed by mode come back with the largest, the extra
        coefficients zero: the same polynomial.

        >>> import numpy as np
        >>> from t3toolbox import PackedVectors
        >>> y = [np.random.randn(3, N) for N in (4, 5)]
        >>> back = PackedVectors.pack(y, N=8).unpack()
        >>> print([a.shape for a in back], all(bool(np.array_equal(a, b)) for a, b in zip(back, y)))
        [(3, 4), (3, 5)] True
        """
```

`allclose`, `corewise_equal` (ruled, decision 117; the reviewer's detail: different mode sizes raise): their texts in
full, with their doctests, are §4.7's (revision 4; the build pastes them from there).

The module's `__all__` gains `'PackedVectors'` (first); the module docstring gains one sentence after its first
paragraph: "Its per-mode objects (the samples and the outputs of sampling, a fit's probe data) are
:py:class:`PackedVectors`: one packed array with the mode sizes it was packed from." `t3toolbox/__init__.py` imports
and exports `PackedVectors` beside `UniformTuckerTensorTrain` (its `__all__`, after `'UniformTuckerTensorTrain'`), and
its module docstring's list of the uniform classes names it.

The pytree registration, beside the `UniformTuckerTensorTrain`'s, with its comment:

```python
    # PackedVectors as a jax pytree: the array is the (traced) child; the mode sizes, a tuple of Python ints, are the
    # static aux_data (value-hashed: two objects of the same sizes are one compilation key, so a fit that draws a new
    # sample of the same sizes each step does not recompile). Rebuilt through _rebuilt: checked, unless jax's leaves
    # are placeholders.
    jax.tree_util.register_pytree_node(
        PackedVectors,
        lambda v: ((v.array,), v.mode_sizes),
        lambda aux, children: _rebuilt(PackedVectors, children, dict(array=children[0], mode_sizes=aux)),
    )
```

The private helper both classes' unflattens share (after `_accept_packed`; the orchestrator's ruling of 2026-12-03 on the
close's floor finding):

```python
def _rebuilt(
        cls:     type,                       # PackedVectors, or the frontend LeastSquaresBatch
        leaves:  typ.Sequence[object],       # the leaves jax rebuilds it from (tree_leaves of its children)
        fields:  typ.Dict[str, object],      # the constructor's arguments, by name
) -> object:                                 # an instance of cls
    '''A pytree's unflatten: the object made by its constructor, which checks it, when every leaf is a real value
    (an array, a tracer, a ``jax.ShapeDtypeStruct``, a number, ``None``); otherwise its fields set as given, unchecked.
    jax rebuilds a pytree with placeholder leaves to read its structure (older versions on every ``vmap``); such an
    object stays inside jax and is never returned to a user, while a real rebuild is still checked.'''
    if all(leaf is None or isinstance(leaf, numbers.Number) or all(hasattr(leaf, a) for a in ('shape', 'ndim', 'dtype'))
           for leaf in leaves):
        return cls(**fields)
    obj = object.__new__(cls)
    for name, value in fields.items():
        object.__setattr__(obj, name, value)
    return obj
```

**After part A's build review (`k4/steps/stepA5.py`; the orchestrator's rulings on `../K4_partA_REVIEW_r1.md`'s
finding 1 and minor 3).** `stepA2.py` builds the two texts above; `stepA5.py` replaces them with the three below. The
rule is narrowed: the object is built unchecked only when every leaf is one of jax's placeholders (a bare `object()`,
what the floor's jax uses on every `vmap`; jax's own `PytreeLeaf`, what current jax uses on the error path of an
`in_axes` that does not match, recognised by its name and module and not imported), so a `tree_map` to shapes, lists,
strings or `None` is refused by the constructor; and the helper moves to `t3toolbox/backend/common.py` (after
`ExplicitEquality`), where the ragged classes could share it later. The `PackedVectors` registration:

```python
    # PackedVectors as a jax pytree: the array is the (traced) child; the mode sizes, a tuple of Python ints, are the
    # static aux_data (value-hashed: two objects of the same sizes are one compilation key, so a fit that draws a new
    # sample of the same sizes each step does not recompile). Rebuilt through common._rebuilt: checked, unless jax's
    # leaves are its placeholders.
    jax.tree_util.register_pytree_node(
        PackedVectors,
        lambda v: ((v.array,), v.mode_sizes),
        lambda aux, children: common._rebuilt(PackedVectors, children, dict(array=children[0], mode_sizes=aux)),
    )
```

The helper, in `t3toolbox/backend/common.py`:

```python
def _rebuilt(
        cls:     type,                       # a pytree class whose constructor checks the structure
        leaves:  typ.Sequence[object],       # the leaves jax rebuilds it from (tree_leaves of its children)
        fields:  typ.Dict[str, object],      # the constructor's arguments, by name
) -> object:                                 # an instance of cls
    '''A pytree's unflatten that checks every real rebuild. jax rebuilds a pytree from placeholder leaves to read its
    structure (older versions on every ``vmap``, newer ones when an ``in_axes`` does not match), which a checking
    constructor would refuse; so the fields are set unchecked only when every leaf is one of jax's placeholders, a
    bare ``object()`` or jax's own ``PytreeLeaf`` (read by its name, not imported). Any other rebuild, a ``tree_map``
    among them, goes through the constructor.'''
    if leaves and all(type(leaf) is object or (type(leaf).__name__ == 'PytreeLeaf'
                                              and type(leaf).__module__.startswith('jax')) for leaf in leaves):
        obj = object.__new__(cls)
        for name, value in fields.items():
            object.__setattr__(obj, name, value)
        return obj
    return cls(**fields)
```

The frontend batch's registration in `t3toolbox/fitting.py` (which gains `import t3toolbox.backend.common as common`
after `import t3toolbox.backend.ufv_conversions as ufv_conversions`), its last lines:

```python
    # Rebuilt through common._rebuilt: checked, unless jax's leaves are its placeholders.
    jax.tree_util.register_pytree_node(
        LeastSquaresBatch,
        lambda b: (tuple(getattr(b, name) for name in _BATCH_FIELDS), (b.kind, b.order)),
        lambda aux, children: common._rebuilt(LeastSquaresBatch, jax.tree_util.tree_leaves(children),
                                              dict(zip(('kind', 'order') + _BATCH_FIELDS, aux + tuple(children)))))
```

---

## 3. The frontend `LeastSquaresBatch`: the texts in full

The class docstring (its doctest run on the prototype: `drafts/doc_batch.txt`):

```python
@dataclass(frozen=True, eq=False, init=False)
class LeastSquaresBatch:
    """The measurements of a least-squares fit, for the frontend: their kind and jet shape, the sample, the data and the
    two weights, ragged for a :py:class:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain` and packed for a
    :py:class:`~t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain`.

    The frontend twin of :py:class:`t3toolbox.backend.fitting.LeastSquaresBatch` (the same name, one level down), with
    the same fields and arguments: ``LeastSquaresBatch(kind, order, sample, y, *, block_weight=None, full_weight=None,
    minibatch_scale=None, drawn_indices=None)``. What it adds is the widths: packed, its per-mode members (the sample of
    probe and apply, the probe kind's ``y`` and full weight) are
    :py:class:`~t3toolbox.uniform_tucker_tensor_train.PackedVectors`, which carry the mode sizes they were packed from,
    so a packed batch is checked against a point where it enters. Apply's and entries' data, the entries index (one
    integer array ``(d,) + W`` when packed) and the block weight have no edge and are bare arrays. :py:attr:`data` is
    the backend batch of the same fields, what the frontend hands the backend (a ``PackedVectors`` as its ``.array``).

    Make it ragged, from tuples or lists of ``d`` arrays, and pack it once with :py:meth:`pack` for a uniform point;
    :py:meth:`unpack` is the way back.
    Made with packed members (``PackedVectors(y_array, (4, 5, 6))``), it checks that they agree in their mode sizes and
    their width. Checked when it is made, always (structural): the kind and the order; each member in a form its field
    has; the per-mode members in one form. A registered jax pytree: the members are its children (a ``PackedVectors``
    with its mode sizes static), the kind and the order static; it is checked again when jax rebuilds it.

    Every frontend entry (:py:func:`local_model`, the optimizers, a validation batch, the batch a draw returns) takes
    this class, and refuses the backend's: a ragged point a ragged batch, a uniform point a packed batch of its mode
    sizes and its ``N``. A batch of a user's own type passes with its arrays unread; its ``check``, if it has one, is
    called where it enters. ``==`` is not defined (compare the fields you mean).

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox as t3t
    >>> from t3toolbox.fitting import LeastSquaresBatch
    >>> np.random.seed(0)
    >>> x = t3t.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> ww = [np.random.randn(30, N) for N in x.shape]                 # W = (30,)
    >>> batch = LeastSquaresBatch('probe', (), ww, x.probe(ww))         # ragged: lists of d arrays
    >>> print(batch)
    t3toolbox.fitting.LeastSquaresBatch(kind='probe', order=(), ragged)
    >>> packed = batch.pack()                                          # once; N = the largest mode size
    >>> print(packed)
    t3toolbox.fitting.LeastSquaresBatch(kind='probe', order=(), packed, mode_sizes=(4, 5, 6), N=6)
    >>> print(type(packed.sample).__name__, packed.sample.array.shape, packed.n_measurements)
    PackedVectors (3, 30, 6) 30

    The backend gets ``.data``, the same fields as bare arrays:

    >>> print(type(packed.data).__module__, type(packed.data.sample).__name__)
    t3toolbox.backend.fitting ndarray

    Packed members state their mode sizes, and must agree:

    >>> from t3toolbox import PackedVectors
    >>> y_bad = PackedVectors.pack([np.zeros((30, N)) for N in (4, 5, 5)])
    >>> LeastSquaresBatch('probe', (), packed.sample, y_bad)          # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: t3toolbox.fitting.LeastSquaresBatch: the data y has the mode sizes (4, 5, 5), where the sample ...
    """
```

`data`: `"""The backend batch (:py:class:`t3toolbox.backend.fitting.LeastSquaresBatch`) of the same fields, each
PackedVectors as its array: what the frontend hands the backend, and what an oracle receives."""`

`pack`:

```python
        """This batch packed for the uniform layer: the sample of probe and apply and a probe ``y`` and full weight as
        :py:class:`~t3toolbox.uniform_tucker_tensor_train.PackedVectors` of the mode sizes they were given with, the
        entries index as one array ``(d,) + W``; the rest unchanged. ``N`` is the width, by default the largest mode
        size of the ragged per-mode members (the sample's, or a probe ``y``'s or full weight's when there is no sample);
        a uniform point padded wider takes a batch packed to its ``N`` (``batch.pack(N=x.N)``). No tensor is needed. A
        batch with no per-mode member (made for ``data_metric`` alone) has nothing to pack: a ``ValueError``. The
        packing is :py:func:`t3toolbox.backend.uniform_fitting.pack_batch`, whose refusals it shares, in its own words:
        ragged members of different mode sizes (the sample's, ``y``'s and the full weight's arrays, mode by mode, whose
        widths the padding would lose), a probe object whose modes differ before the edge, an ``N`` below a mode size:
        each a ``ValueError``. A batch packed already raises a ``TypeError``."""
```

`unpack` (decision 120; its doctest run on the prototype, `drafts/doc_batch_unpack.txt`):

```python
        """This batch ragged, the inverse of :py:meth:`pack`: each
        :py:class:`~t3toolbox.uniform_tucker_tensor_train.PackedVectors` member (the sample of probe and apply, a probe
        ``y`` and full weight) as its :py:meth:`~t3toolbox.uniform_tucker_tensor_train.PackedVectors.unpack`, a tuple of
        ``d`` arrays of the real widths (it carries its mode sizes, so no argument is needed); the entries index, one
        array ``(d,) + W``, as :py:func:`t3toolbox.backend.packing.unpack_index` gives it, a tuple of ``d`` integer
        arrays, numpy's multi-index (``dense[tuple(index)]``). Every other member is the same object (apply's and
        entries' ``y`` and full weight, which have no edge, the block weight, ``minibatch_scale`` and
        ``drawn_indices``: a drawn batch stays a draw). A new batch; on numpy its unpacked members are views of the
        packed arrays (copy one before writing into it). Input jets packed with jet sizes that differed by mode come
        back with the largest, the extra coefficients zero: the same polynomial. Traceable (static slices).

        For a ragged point, which takes a ragged batch. A batch that is ragged already raises a ``TypeError``, as
        :py:meth:`pack` does on a packed one: one operation, one form in and the other out; a batch with no per-mode
        member has nothing to unpack: a ``ValueError``.

        >>> import numpy as np
        >>> from t3toolbox.fitting import LeastSquaresBatch
        >>> np.random.seed(0)
        >>> ww = [np.random.randn(5, N) for N in (4, 5, 6)]                  # W = (5,)
        >>> y = [np.random.randn(5, N) for N in (4, 5, 6)]
        >>> packed = LeastSquaresBatch('probe', (), ww, y).pack(N=8)
        >>> ragged = packed.unpack()                               # the ragged batch: the widths from the mode sizes
        >>> print(ragged)
        t3toolbox.fitting.LeastSquaresBatch(kind='probe', order=(), ragged)
        >>> print([a.shape for a in ragged.sample], all(bool(np.array_equal(a, b)) for a, b in zip(ragged.y, y)))
        [(5, 4), (5, 5), (5, 6)] True
        >>> index = (np.array([3, 0]), np.array([1, 4]), np.array([2, 5]))   # an entries batch: the index comes back as
        >>> back = LeastSquaresBatch('entries', (), index, np.zeros(2)).pack().unpack()   # numpy's multi-index, a tuple
        >>> print(type(back.sample).__name__, [i.tolist() for i in back.sample])
        tuple [[3, 0], [1, 4], [2, 5]]
        >>> ragged.unpack()                                                # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
            ...
        TypeError: t3toolbox.fitting.LeastSquaresBatch.unpack: this batch is ragged already
        """
```

`take`:

```python
        """A draw: the samples at ``indices`` (flat over ``W``), in this batch's form, with ``minibatch_scale = n / b``
        and ``drawn_indices = indices``: :py:meth:`t3toolbox.backend.fitting.LeastSquaresBatch.take` on :py:attr:`data`,
        its packed members wrapped again with this batch's mode sizes. Traceable, ``b`` static; what a draw for the
        stochastic optimizers returns (``draw=lambda rng: batch.take(rng.choice(n, b, replace=False))``). The drawn
        members' padding is the batch's own, as given (a batch made by :py:meth:`pack` has zeros there)."""
```

`data_metric`:

```python
        """The data metric of this batch, ``M r = gamma * block_weight**2 * full_weight**2 * r``
        (:py:meth:`t3toolbox.backend.fitting.LeastSquaresBatch.data_metric` on :py:attr:`data`), ``r`` in this batch's
        form: for the probe kind a tuple or a list of ``d`` arrays on a ragged batch, a
        :py:class:`~t3toolbox.uniform_tucker_tensor_train.PackedVectors` of the batch's mode sizes on a packed one
        (the result a ``PackedVectors`` of the same sizes, its padding exactly zero whatever ``r``'s held: the padding
        is selected away with the mode sizes, which the backend metric does not have); for apply and entries one array.
        ``r`` of the other form raises a ``TypeError``; a ``PackedVectors`` of other mode sizes or width a
        ``ValueError``."""
```

`check`:

```python
        """Check this batch structurally against a model's mode sizes ``shape`` and stack ``stack_shape``: the backend
        :py:meth:`~t3toolbox.backend.fitting.LeastSquaresBatch.check` on the ragged members, the same verdict on a batch
        and on its packed form. A packed batch first compares its mode sizes with ``shape`` (a ``ValueError``), then is
        checked on its members unpacked with them. The frontend's entries make the checks they need themselves; this is
        for a user who wants a batch checked before it is used."""
```

`n_measurements`: `"""The number of samples, prod(W): the population a draw takes from."""`

`__repr__` (both classes; structure only, never the arrays; never raises): frontend
`t3toolbox.fitting.LeastSquaresBatch(kind='probe', order=(), packed, mode_sizes=(4, 5, 6), N=6)` (ragged: `ragged`; an
entries batch packed: `packed` with no mode sizes; no per-mode member: `no per-mode member`); backend
`t3toolbox.backend.fitting.LeastSquaresBatch(kind='apply', order=(), ragged)` (`packed` for one array).

`prepare_batch` (private; its docstring replaced):

```python
    '''The frontend's handling of a batch where it enters (private to the frontend; :py:func:`local_model`, the
    optimizers, a validation batch and each batch a user's draw returns share it): a frontend
    :py:class:`LeastSquaresBatch` is refused in the other layer's form and, on the uniform layer, of other mode sizes or
    width (two static tuples); then, on both layers, it is checked whole
    (``batch.check(x.shape, stack_shape=x.stack_shape)``, a packed one on its members unpacked with its mode sizes:
    structural, before any work), unless ``check=False`` (a draw's batch, every step). It returns the batch's
    :py:attr:`~LeastSquaresBatch.data`, the backend batch. A backend ``LeastSquaresBatch`` is refused (its packed
    members carry no widths, so nothing could compare them); a batch of any other type, a user's own, passes with its
    arrays unread, its ``check`` called if it has one. The engine checks the packed form again on every call (the
    backend user's checks).'''
```

**Part A's interim texts** (part A's tree still takes the backend batch, and a ragged frontend batch on a uniform point, packing it; part R replaces each by the final text above). The class docstring's paragraph on the entries, in place of its paragraph "Every frontend entry ...":

```text
    Every frontend entry (:py:func:`local_model`, the optimizers, a validation batch, the batch a draw returns) takes
    this class: a ragged point a ragged batch, a uniform point a packed batch of its mode sizes and its ``N``; a packed
    batch on a ragged point is refused (:py:meth:`unpack` is the way back). A ragged batch on a uniform point is packed
    there to the point's ``N``, and a backend :py:class:`t3toolbox.backend.fitting.LeastSquaresBatch` is still taken as
    before. A batch of a user's own type passes with its arrays unread; its ``check``, if it has one, is called where it
    enters. ``==`` is not defined (compare the fields you mean).
```

`prepare_batch`'s docstring:

```text
    '''The frontend's batch handling, the one place for it (private to the frontend; the optimizers and
    :py:func:`local_model` share it). A frontend :py:class:`LeastSquaresBatch` packed for a uniform ``x`` must have its
    mode sizes and its ``N`` (two static tuples), and is checked whole (``batch.check(x.shape,
    stack_shape=x.stack_shape)``, on its members unpacked with its mode sizes: structural, before any work) unless
    ``check=False``; a packed one is refused for a ragged ``x``; the backend gets its
    :py:attr:`~LeastSquaresBatch.data`.
    A ragged frontend batch, and a backend ``LeastSquaresBatch``, are checked (``batch.check``, when the batch has it;
    O-18: the data and the full weight of a stacked ``x`` carry its stack ``C``, of size 1 where they are shared) and,
    for a uniform ``x``, packed with :py:func:`~t3toolbox.backend.uniform_fitting.pack_batch`. A backend batch already
    packed for a uniform ``x`` is neither checked (the checker reads the ragged form) nor packed again; a batch of
    another type passes unchanged, its ``check`` called if it has one.'''
```

---

## 4. The other texts that change, in full (revision 3)

Every text below is written for the **end state** (after part R) and read by `k4/prose4_apply.py TREE`, which pastes it
into a tree: a block `<!-- DOC file::Qualname -->` replaces the whole docstring of that object (`<module>` for the
module docstring; the text as it reads, dedented; the script indents it and closes it); a block `<!-- PAIR file -->`
holds `OLD` and `NEW` texts split by a line `=== NEW`, each `OLD` occurring exactly once in the file. **The texts before**
are generated from the tree, not retyped: `python3 k4/prose4_apply.py --before REPO > k4/prose4_before.md` writes the
current docstring of every `DOC` target (record: `k4/prose4_before.md`, from `2b4965ae`). Every doctest below was run
on the prototype (`proto_edit.py`, `_r1`, `_r2`, `_r3`, then `prose4_apply.py`; the module doctests of the six touched
modules pass: §4.13). **Which part applies what:** the texts of the uniform methods (§4.1, §4.2), the fitting and
optimizers texts (§4.3 to §4.6) and the pages (§4.9) are part R's (they describe the refusals). Part A's tree accepts
the new forms beside today's. For part A each uniform method keeps today's docstring and gains **one sentence, by kind
of method**, true of part A's tree (part R replaces the docstring by the text below):

- `apply`, `apply_corewise_transpose`, `apply_corewise_tangent`, `apply_corewise_hessian`, `UT3Tangent.apply`,
  `UT3Tangent.apply_transpose`: "``ww`` may also be a :py:class:`PackedVectors` of this tensor's mode sizes and ``N``
  (its mode sizes and width are then checked)." (for `UT3Tangent.apply_transpose`, "of the frame's mode sizes").
- `probe`, `probe_corewise_tangent`, `UT3Tangent.probe`: "``ww`` may also be a :py:class:`PackedVectors` of this
  tensor's mode sizes and ``N`` (its mode sizes and width are then checked); the result is then a ``PackedVectors`` of
  the same mode sizes." (`UT3Tangent.probe`: "this tangent's").
- `probe_corewise_transpose`, `probe_corewise_hessian`, `UT3Tangent.probe_transpose`: "``ww`` and ``c`` may also be
  :py:class:`PackedVectors` of this tensor's mode sizes and ``N`` (each then checked)." (`UT3Tangent.probe_transpose`:
  "of the frame's mode sizes").
- `unscale_coordinates`: "``scales`` may also be a :py:class:`PackedVectors` of shape ``(d, N)`` with this tensor's mode
  sizes and ``N`` (then checked by its mode sizes; the ragged form by ``check_coordinate_scales`` as before)."
- The entries methods (`entries`, `entries_corewise_transpose`, `entries_corewise_tangent`, `entries_corewise_hessian`,
  `UT3Tangent.entries`, `UT3Tangent.entries_transpose`): **unchanged in part A** (they still take a tuple, a list or an
  array; the refusal of a tuple is part R's).
- `prepare_batch` (private): part A still takes the backend batch, so §3's docstring (which says it is refused) is part
  R's; part A's tree has an interim docstring, written in `k4/steps/stepA3.py` (`NEW_PB`).

`PackedVectors`, the frontend batch (§2, §3, but §3's `prepare_batch`), `allclose` / `corewise_equal` (§4.7) and
the backend batch's sentence and `__repr__` (§4.5) are part A's and true of every later tree. Part A's blocks are as
built: where a line passed 120 columns once indented, the block is re-wrapped and a doctest's exception line cut to
`...` under `IGNORE_EXCEPTION_DETAIL`, the words unchanged (decision 126).

**One wording, everywhere** (the finite-junk promise until K5): "Its padding may hold any finite value; it does not reach
a real entry." A refusal's words are §0's.

### 4.1 `UniformTuckerTensorTrain` (`t3toolbox/uniform_tucker_tensor_train.py`)

The module docstring gains one paragraph after its first (§2 had the sentence; here in place):

<!-- PAIR t3toolbox/uniform_tucker_tensor_train.py -->
```text
ragged layer* -- see ``docs/uniform_equivalence_contract.md`` and the other ``docs/uniform_*.md`` notes.

"""
=== NEW
ragged layer* -- see ``docs/uniform_equivalence_contract.md`` and the other ``docs/uniform_*.md`` notes.

Its per-mode objects (the input jets of ``probe`` and ``apply``, what ``probe`` returns, a fit's probe data) are
:py:class:`PackedVectors`: one packed array with the mode sizes it was packed from. The entries index is one integer
array ``(d,) + W``.
"""
```

<!-- DOC t3toolbox/uniform_tucker_tensor_train.py::UniformTuckerTensorTrain.entries -->
```text
Entry/entries of the represented dense tensor at ``index``, evaluated without forming it: the uniform twin of
:py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.entries` (one call of
:py:func:`~t3toolbox.backend.ut3_sampling.ut3_entries`).

``index`` is one integer array of shape ``(d,) + W``, row ``m`` the coordinates in mode ``m``: numpy's
multi-index stacked, ``np.stack(idx)``, or :py:func:`t3toolbox.backend.packing.pack_index` of it, which checks
the members first. (A fit names no backend module: its batch packs its own index. A direct call on numpy's
multi-index is the one place a frontend user names ``packing``.) The result is the ragged method's at
``tuple(index)``, of shape ``W + C``. An index has no edge: nothing is padded, and a negative coordinate counts
from its mode's own size, not from the padded ``N``. Every way of asking for entries, ragged and uniform:
``docs/entries_apply_probe.md``, "The ways of asking for entries". Precondition-free (exact for any cores).

Raises
------
TypeError
    If ``index`` is a tuple or a list (numpy's multi-index is the ragged layer's form: pack it with
    ``packing.pack_index(index)``), a :py:class:`PackedVectors`, or anything but one array.
ValueError
    If ``index`` does not have ``d`` rows, or its dtype is not an integer one (a bool array included).
IndexError
    If a coordinate of a numpy index is out of range for its mode (a jax index is not checked).

Examples
--------
>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> import t3toolbox.uniform_tucker_tensor_train as ut3
>>> from t3toolbox.backend.packing import pack_index
>>> np.random.seed(0)
>>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
>>> print(bool(abs(float(x.entries(np.array([3, 5, 7]))) - float(x.to_dense()[3, 5, 7])) < 1e-9))
True
>>> idx = (np.array([3, 0, 9]), np.array([5, 1, 10]), np.array([7, 2, 11]))      # numpy's multi-index, W = (3,)
>>> print(bool(np.allclose(x.entries(pack_index(idx)), x.to_dense()[idx])))
True
>>> x.entries(idx)                                          # doctest: +IGNORE_EXCEPTION_DETAIL
Traceback (most recent call last):
    ...
TypeError: UniformTuckerTensorTrain.entries: index is one integer array of shape (d,)+W ...
```

<!-- DOC t3toolbox/uniform_tucker_tensor_train.py::UniformTuckerTensorTrain.apply -->
```text
Contract the represented tensor with vectors in **all** modes, without forming it: the uniform twin of
:py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.apply` (one call of
:py:func:`~t3toolbox.backend.ut3_sampling.ut3_apply` on ``ww.array``; a scalar per sample and stack element).

``ww`` is a :py:class:`PackedVectors` of this tensor's mode sizes and width ``N``: ``PackedVectors.pack(ww,
N=x.N)`` from the ragged input jets (with ``order=order`` when their jet sizes differ by mode). Its padding may
hold any finite value; it does not reach a real entry. Precondition-free (exact for any cores).

Raises
------
TypeError
    If ``ww`` is not a :py:class:`PackedVectors` (a tuple or a list: pack it once, ``PackedVectors.pack(ww,
    N=x.N)``; one bare array: wrap it with its mode sizes, ``PackedVectors(array, x.shape)``).
ValueError
    If ``ww``'s mode sizes are not this tensor's ``shape``, or its width is not this tensor's ``N``.

Examples
--------
>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> import t3toolbox.uniform_tucker_tensor_train as ut3
>>> np.random.seed(0)
>>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
>>> ww = (np.random.randn(10), np.random.randn(11), np.random.randn(12))
>>> print(bool(np.allclose(x.apply(ut3.PackedVectors.pack(ww)), np.einsum('ijk,i,j,k->', x.to_dense(), *ww))))
True
>>> x.apply(ww)                                             # doctest: +IGNORE_EXCEPTION_DETAIL
Traceback (most recent call last):
    ...
TypeError: UniformTuckerTensorTrain.apply: ww is a PackedVectors, the packed array with the mode sizes ...
```

<!-- DOC t3toolbox/uniform_tucker_tensor_train.py::UniformTuckerTensorTrain.probe -->
```text
Probe: contract all-but-one mode, for each mode (leaving mode ``i`` free), without forming the dense tensor:
the uniform twin of :py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.probe` (one call of
:py:func:`~t3toolbox.backend.ut3_sampling.ut3_probe` on ``ww.array``).

``ww`` is a :py:class:`PackedVectors` of this tensor's mode sizes and width ``N`` (``PackedVectors.pack(ww,
N=x.N)`` from the ragged input jets); its padding may hold any finite value; it does not reach a real entry. The
result is a ``PackedVectors`` of this tensor's mode sizes, ``(d,) + F + W + C + (N,)``, its padding exactly
zero; ``.unpack()`` gives the ``d`` arrays of the ragged method, ``F + W + C + (Ni,)``. The probe stack ``W``
(on ``ww``) is frame-inner with the T3 stack ``C``. Precondition-free.

Raises
------
TypeError
    If ``ww`` is not a :py:class:`PackedVectors` (a tuple or a list: pack it once, ``PackedVectors.pack(ww,
    N=x.N)``; one bare array: wrap it with its mode sizes, ``PackedVectors(array, x.shape)``).
ValueError
    If ``ww``'s mode sizes are not this tensor's ``shape``, or its width is not this tensor's ``N``.

See Also
--------
apply entries probe_corewise_tangent

Examples
--------
>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> import t3toolbox.uniform_tucker_tensor_train as ut3
>>> np.random.seed(0)
>>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
>>> ww = (np.random.randn(10), np.random.randn(11), np.random.randn(12))
>>> zz = x.probe(ut3.PackedVectors.pack(ww))                # a PackedVectors, the mode sizes x.shape
>>> print(zz.mode_sizes, [z.shape for z in zz.unpack()])    # one free mode each: (Ni,)
(10, 11, 12) [(10,), (11,), (12,)]
>>> print(bool(np.allclose(zz.unpack()[0], np.einsum('ijk,j,k->i', x.to_dense(), ww[1], ww[2]))))
True
```

<!-- DOC t3toolbox/uniform_tucker_tensor_train.py::UniformTuckerTensorTrain.apply_corewise_transpose -->
```text
Corewise (non-manifold) transpose of :py:meth:`apply`: gradient of ``apply(X(cores), ww)`` w.r.t. the
supercores (treated as free variables) -- for a core-wise optimizer (Adam, L-BFGS).

Returns the raw gradient supercores ``(tucker_grad, tt_grad)`` (a gradient, NOT a tensor). The Section 6.3
``(U,L,R)->G`` substitution; no orthogonality required. ``ww`` is a :py:class:`PackedVectors` of this tensor's
mode sizes and ``N``, as for :py:meth:`apply`; ``c`` is an element of ``Y`` (``P*`` per sample), one array, with
no metric, as in the ragged method. ``sum_over_samples=True`` (default) sums the apply stack ``W`` (``Jᵀc``; the
Gauss-Newton gradient when ``c = M r``), so the grads are shaped exactly like the supercores; ``False`` keeps
``W`` as a leading grad stack. Uniform twin of
:py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.apply_corewise_transpose`. ``ww`` is refused as in
:py:meth:`apply`; ``c`` given as a ``PackedVectors`` raises a ``TypeError`` (it has no mode axis: its ``.array``
is meant).

See Also
--------
apply probe_corewise_transpose apply_corewise_hessian

Examples
--------
>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> import t3toolbox.uniform_tucker_tensor_train as ut3
>>> np.random.seed(0)
>>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
>>> ww = ut3.PackedVectors.pack([np.random.randn(2, N) for N in (10, 11, 12)])   # apply stack W=(2,)
>>> c = np.random.randn(2)                                 # c, shape=W
>>> gB, gG = x.apply_corewise_transpose(ww, c=c)
>>> print(gB.shape == x.tucker_supercore.shape, gG.shape == x.tt_supercore.shape)   # sum W -> core shapes
True True
>>> kB, kG = x.apply_corewise_transpose(ww, c=c, sum_over_samples=False)
>>> print(kB.shape, kG.shape)                              # keep W: a leading (2,) grad stack
(3, 2, 6, 12) (3, 2, 3, 6, 3)
```

<!-- DOC t3toolbox/uniform_tucker_tensor_train.py::UniformTuckerTensorTrain.entries_corewise_transpose -->
```text
Corewise transpose of :py:meth:`entries`: gradient w.r.t. the supercores (= the one-hot
:py:meth:`apply_corewise_transpose`, scattering ``c`` at ``index``). ``index`` is one integer array ``(d,) +
W``, as for :py:meth:`entries` (a tuple or a list is refused, naming ``packing.pack_index``); ``c`` one array.
See :py:meth:`apply_corewise_transpose` for the return contract and ``sum_over_samples``.
```

<!-- DOC t3toolbox/uniform_tucker_tensor_train.py::UniformTuckerTensorTrain.probe_corewise_transpose -->
```text
Corewise transpose of :py:meth:`probe`: gradient w.r.t. the supercores. Like
:py:meth:`apply_corewise_transpose` but ``c`` carries one free mode per probe: ``ww`` and ``c`` are
:py:class:`PackedVectors` of this tensor's mode sizes and ``N`` (``c`` as :py:meth:`probe` returns it, or
``dataclasses.replace(z, array=...)`` of it), each refused as in :py:meth:`probe`; their padding may hold any
finite value; it does not reach a real entry. See :py:meth:`apply_corewise_transpose` for the return contract
and ``sum_over_samples``.
```

<!-- DOC t3toolbox/uniform_tucker_tensor_train.py::UniformTuckerTensorTrain.probe_corewise_tangent -->
```text
The corewise forward derivative of :py:meth:`probe` on supercores: ``J x_dot`` along ``core_directions``, the
pair of supercores (``y.data[:2]`` of a uniform train ``y`` holding the direction). The uniform mirror of
:py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.probe_corewise_tangent`; the directions' padding is
never read. ``ww`` is a :py:class:`PackedVectors`, as for :py:meth:`probe`, and the result is one: this tensor's
mode sizes, ``(d,) + F + W + K + C + (N,)``, its padding exactly zero.
```

<!-- DOC t3toolbox/uniform_tucker_tensor_train.py::UniformTuckerTensorTrain.probe_corewise_hessian -->
```text
The corewise Hessian of :py:meth:`probe` on supercores: the second derivative of ``<c, z>`` in the
supercores, applied to ``core_directions`` (as :py:meth:`probe_corewise_tangent` takes them). The uniform mirror
of :py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.probe_corewise_hessian`; the output's padding is
exactly zero. ``ww`` and ``c`` are :py:class:`PackedVectors` of this tensor's mode sizes and ``N``, each refused
as in :py:meth:`probe`.
```

<!-- DOC t3toolbox/uniform_tucker_tensor_train.py::UniformTuckerTensorTrain.apply_corewise_tangent -->
```text
The corewise forward derivative of :py:meth:`apply` on supercores: ``J x_dot`` along ``core_directions``, the
pair of supercores (``y.data[:2]`` of a uniform train ``y`` holding the direction). The uniform mirror of
:py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.apply_corewise_tangent`; the directions' padding is
never read. ``ww`` is a :py:class:`PackedVectors`, as for :py:meth:`apply`.
```

<!-- DOC t3toolbox/uniform_tucker_tensor_train.py::UniformTuckerTensorTrain.apply_corewise_hessian -->
```text
The corewise Hessian of :py:meth:`apply` on supercores: the second derivative of ``<c, z>`` in the
supercores, applied to ``core_directions`` (as :py:meth:`apply_corewise_tangent` takes them). The uniform mirror
of :py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.apply_corewise_hessian`; the output's padding is
exactly zero. ``ww`` is a :py:class:`PackedVectors`, as for :py:meth:`apply`; ``c`` one array (a
``PackedVectors`` there raises a ``TypeError``: it has no mode axis).
```

<!-- DOC t3toolbox/uniform_tucker_tensor_train.py::UniformTuckerTensorTrain.entries_corewise_tangent -->
```text
The corewise forward derivative of :py:meth:`entries` on supercores: ``J x_dot`` along ``core_directions``,
the pair of supercores (``y.data[:2]`` of a uniform train ``y`` holding the direction). The uniform mirror of
:py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.entries_corewise_tangent`; the directions' padding is
never read. ``index`` is one integer array ``(d,) + W``, as for :py:meth:`entries`.
```

<!-- DOC t3toolbox/uniform_tucker_tensor_train.py::UniformTuckerTensorTrain.entries_corewise_hessian -->
```text
The corewise Hessian of :py:meth:`entries` on supercores: the second derivative of ``<c, z>`` in the
supercores, applied to ``core_directions`` (as :py:meth:`entries_corewise_tangent` takes them). The uniform
mirror of :py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.entries_corewise_hessian`; the output's
padding is exactly zero. ``index`` is one integer array ``(d,) + W``, as for :py:meth:`entries`; ``c`` one
array.
```

<!-- DOC t3toolbox/uniform_tucker_tensor_train.py::UniformTuckerTensorTrain.unscale_coordinates -->
```text
This tensor, fitted in rescaled coordinates, as a function of the original coordinates.

The uniform twin of :py:meth:`t3toolbox.tucker_tensor_train.TuckerTensorTrain.unscale_coordinates`: if the
sample of a fit had coordinate ``j`` of mode ``i`` multiplied by ``scales[i][j]``
(:py:func:`t3toolbox.fitting.rescale_coordinates`), this returns the fitted tensor in the original coordinates.
``scales`` is the ragged sequence that was given there, packed: a :py:class:`PackedVectors` of shape ``(d, N)``
with this tensor's mode sizes and ``N`` (``PackedVectors.pack(scales, N=x.N)``); its padding may hold any finite
value; it does not reach a real entry. The ranks and the masks stay. It calls
:py:func:`t3toolbox.backend.data_preparation.ut3_unscale_coordinates` on ``scales.array``.

Raises
------
TypeError
    If ``scales`` is not a :py:class:`PackedVectors` (a tuple or a list: ``PackedVectors.pack(scales, N=x.N)``).
ValueError
    If its mode sizes are not this tensor's ``shape``, its width not this tensor's ``N``, or its array not ``(d,
    N)`` (one scale per coordinate).

Examples
--------
>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> import t3toolbox.uniform_tucker_tensor_train as ut3
>>> np.random.seed(0)
>>> x_fitted = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
>>> scales = [10.0 ** np.random.randn(N) for N in x_fitted.shape]   # one scale per coordinate
>>> ux = ut3.UniformTuckerTensorTrain.from_t3(x_fitted)
>>> ux_original = ux.unscale_coordinates(ut3.PackedVectors.pack(scales, N=ux.N))
>>> print(ux_original.tucker_supercore.shape, ux_original.shape)
(3, 3, 6) (4, 5, 6)
>>> print(np.allclose(ux_original.to_dense(), x_fitted.unscale_coordinates(scales).to_dense()))   # as on ragged
True
```

The signature comments of the twelve methods and of `unscale_coordinates` are §1's. The private helpers (`_require_packed`,
`_require_index_array`, `_given_where_packed`) carry the one-line docstrings of `k4/proto_packed_vectors.py.txt`, with
`_require_packed`'s `noun` parameter (§1) and U7's reader of an object of no edge (`_require_no_edge(value, name, who)`,
"A ``c`` of no mode axis: one array; a ``PackedVectors`` refused (U7).").

### 4.2 `UT3Tangent` (`t3toolbox/uniform_manifold.py`)

<!-- DOC t3toolbox/uniform_manifold.py::UT3Tangent.probe -->
```text
Probe this tangent vector: the single-sample bare Jacobian ``𝒥`` (contract all-but-one mode, for each mode).
Uniform twin of :py:meth:`~t3toolbox.manifold.T3Tangent.probe`. ``ww`` is a
:py:class:`~t3toolbox.uniform_tucker_tensor_train.PackedVectors` of this tangent's mode sizes and its frame's
``N`` (its padding may hold any finite value; it does not reach a real entry); the result is a ``PackedVectors``
of the same mode sizes, ``(d,) + F + W + K + C + (N,)``, its padding exactly zero. The bare ``𝒥`` (no gauge
projector ``Π``). ``ww`` is refused as in
:py:meth:`~t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.probe`.

Examples
--------
>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> import t3toolbox.uniform_tucker_tensor_train as ut3
>>> import t3toolbox.uniform_manifold as ut3m
>>> import t3toolbox.backend.probing as t3p
>>> np.random.seed(0)
>>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
>>> v = ut3m.UNIFORM_COREWISE.randn(ut3m.UNIFORM_MANIFOLD.frame(x))
>>> ww = (np.random.randn(2, 10), np.random.randn(2, 11), np.random.randn(2, 12))   # probe stack W=(2,)
>>> zz = v.probe(ut3.PackedVectors.pack(ww))
>>> print(zz.array.shape, zz.unpack()[0].shape)            # (d,) + W + (N,); mode 0: W + K + C + (N0,)
(3, 2, 12) (2, 10)
>>> print(bool(max(float(np.linalg.norm(a - b))
...                for a, b in zip(zz.unpack(), t3p.dense_probe(v.to_dense(), ww))) < 1e-9))   # dense reference
True
```

<!-- DOC t3toolbox/uniform_manifold.py::UT3Tangent.apply -->
```text
Apply this tangent vector in all modes (the all-modes special case of :py:meth:`probe`; a scalar per stack
element, stacked ``W+K+C``). The bare ``𝒥``. Uniform twin of :py:meth:`~t3toolbox.manifold.T3Tangent.apply`;
``ww`` a :py:class:`~t3toolbox.uniform_tucker_tensor_train.PackedVectors`, as for :py:meth:`probe`.

Examples
--------
>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> import t3toolbox.uniform_tucker_tensor_train as ut3
>>> import t3toolbox.uniform_manifold as ut3m
>>> np.random.seed(0)
>>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
>>> v = ut3m.UNIFORM_COREWISE.randn(ut3m.UNIFORM_MANIFOLD.frame(x))
>>> ww = (np.random.randn(10), np.random.randn(11), np.random.randn(12))
>>> Jv = v.apply(ut3.PackedVectors.pack(ww))
>>> print(bool(abs(float(Jv) - float(np.einsum('ijk,i,j,k->', v.to_dense(), *ww))) < 1e-9))
True
```

<!-- DOC t3toolbox/uniform_manifold.py::UT3Tangent.entries -->
```text
Entries of the dense tangent at ``index`` (= :py:meth:`apply` with unit vectors, by fiber slicing). The bare
``𝒥``. Uniform twin of :py:meth:`~t3toolbox.manifold.T3Tangent.entries`. ``index`` is one integer array ``(d,) +
W``, as for :py:meth:`~t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.entries` (a tuple or a
list is refused, naming ``packing.pack_index``).

Examples
--------
>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> import t3toolbox.uniform_tucker_tensor_train as ut3
>>> import t3toolbox.uniform_manifold as ut3m
>>> np.random.seed(0)
>>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
>>> v = ut3m.UNIFORM_COREWISE.randn(ut3m.UNIFORM_MANIFOLD.frame(x))
>>> print(bool(abs(float(v.entries(np.array([3, 5, 7]))) - float(v.to_dense()[3, 5, 7])) < 1e-9))
True
```

<!-- DOC t3toolbox/uniform_manifold.py::UT3Tangent.probe_transpose -->
```text
Apply the transpose ``𝒥ᵀ`` of the probe map to ``c``; returns a :py:class:`UT3Tangent` at ``frame``. The
adjoint of :py:meth:`probe`. Uniform twin of :py:meth:`~t3toolbox.manifold.T3Tangent.probe_transpose`: ``ww``
and ``c`` are :py:class:`~t3toolbox.uniform_tucker_tensor_train.PackedVectors` of the frame's mode sizes and
``N``, ``c`` (an element of ``Y``, with no metric, as there) of the forward probe shape (``W+K+C``); their
padding may hold any finite value; it does not reach a real entry. ``sum_over_samples=True`` (default) sums the
probe stack ``W`` (``K``; ``𝒥ᵀc``, the Gauss-Newton gradient when ``c = M r``), ``False`` keeps it as the
result's tangent stack (``W+K``). The bare ``𝒥ᵀ`` (no gauge projector ``Π``): ``X*`` in a ``UT3Tangent``, before
the projection. Each of ``ww`` and ``c`` is refused as in
:py:meth:`~t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.probe`, against the frame.

See Also
--------
probe apply_transpose

Examples
--------
The defining property -- the adjoint identity ``<c, 𝒥v> = <𝒥ᵀc, v>`` (summed over probes):

>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> import t3toolbox.uniform_tucker_tensor_train as ut3
>>> import t3toolbox.uniform_manifold as ut3m
>>> np.random.seed(0)
>>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
>>> v = ut3m.UNIFORM_COREWISE.randn(ut3m.UNIFORM_MANIFOLD.frame(x))
>>> ww = ut3.PackedVectors.pack([np.random.randn(2, N) for N in (10, 11, 12)])   # probe stack W=(2,)
>>> zz = v.probe(ww)
>>> r = ut3.PackedVectors.pack([np.random.randn(*z.shape) for z in zz.unpack()])
>>> JTr = ut3m.UT3Tangent.probe_transpose(v.frame, ww, c=r)
>>> lhs = sum(float(np.sum(ri * zi)) for ri, zi in zip(r.unpack(), zz.unpack()))
>>> print(bool(abs(lhs - float(JTr.corewise_inner(v))) < 1e-9))
True
>>> keep = ut3m.UT3Tangent.probe_transpose(v.frame, ww, c=r, sum_over_samples=False)
>>> print(keep.tangent_stack_shape, JTr.tangent_stack_shape)        # keep W (=W+K) vs sum W (=K)
(2,) ()
```

<!-- DOC t3toolbox/uniform_manifold.py::UT3Tangent.apply_transpose -->
```text
Apply the transpose ``𝒥ᵀ`` of :py:meth:`apply` -- back-project ``c`` into a tangent at ``frame``. The adjoint
of :py:meth:`apply`. Uniform twin of :py:meth:`~t3toolbox.manifold.T3Tangent.apply_transpose` (``c`` an element
of ``Y``, one array, with no metric, as there); ``ww`` a
:py:class:`~t3toolbox.uniform_tucker_tensor_train.PackedVectors` of the frame's mode sizes and ``N``, as in
:py:meth:`probe_transpose`; ``sum_over_samples`` as there. The bare ``𝒥ᵀ`` (no gauge projector ``Π``): ``X*`` in
a ``UT3Tangent``, before the projection.
```

<!-- DOC t3toolbox/uniform_manifold.py::UT3Tangent.entries_transpose -->
```text
Apply the transpose ``𝒥ᵀ`` of :py:meth:`entries` -- scatter ``c`` at ``index`` into a tangent at ``frame``.
The adjoint of :py:meth:`entries` (= :py:meth:`apply_transpose` with one-hot vectors). Uniform twin of
:py:meth:`~t3toolbox.manifold.T3Tangent.entries_transpose`; ``index`` one integer array ``(d,) + W``, as for
:py:meth:`entries`. The bare ``𝒥ᵀ``: ``X*`` in a ``UT3Tangent``, before the projection.
```

### 4.3 `t3toolbox/fitting.py`

The module docstring's first paragraph and its import line:

<!-- PAIR t3toolbox/fitting.py -->
```text
:py:func:`local_model` builds the local model of an **oracle** (the objective's description, e.g.
:py:class:`LeastSquaresOracle` for ``½‖ω⊙(S(X) − y)‖²``) on a **batch** of data (e.g.
:py:class:`LeastSquaresBatch`) at a point ``X``, linearized through a **geometry**: a :py:class:`LocalModel`
=== NEW
:py:func:`local_model` builds the local model of an **oracle** (the objective's description, e.g.
:py:class:`LeastSquaresOracle` for ``½‖ω⊙(S(X) − y)‖²``) on a **batch** of data (e.g. :py:class:`LeastSquaresBatch`,
ragged for a ``TuckerTensorTrain``, packed once with :py:meth:`LeastSquaresBatch.pack` for a
``UniformTuckerTensorTrain``) at a point ``X``, linearized through a **geometry**: a :py:class:`LocalModel`
```

<!-- PAIR t3toolbox/fitting.py -->
```text
from t3toolbox.backend.fitting import LeastSquaresOracle, LeastSquaresBatch   # one class each, both tiers
=== NEW
from t3toolbox.backend.fitting import LeastSquaresOracle   # one oracle class for both tiers; each tier has its batch
```

`LocalModel`'s docstring, its uniform example and the paragraph on the batch:

<!-- PAIR t3toolbox/fitting.py -->
```text
    The **uniform** layer is the same call with a uniform ``x`` (and a uniform geometry); the batch is packed for it:

    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.uniform_manifold as ut3m
    >>> ux = ut3.UniformTuckerTensorTrain.from_t3(x)
    >>> umodel = fitting.local_model(ut3m.UNIFORM_MANIFOLD, oracle, batch, ux)
    >>> type(umodel).__name__, type(umodel.gradient).__name__
    ('LocalModel', 'UT3Tangent')
=== NEW
    The **uniform** layer is the same call with a uniform ``x`` (and a uniform geometry) and the batch packed once for
    it; a probe-type residual or Jacobian product is then a ``PackedVectors`` (an apply one, as here, one array):

    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.uniform_manifold as ut3m
    >>> ux = ut3.UniformTuckerTensorTrain.from_t3(x)
    >>> umodel = fitting.local_model(ut3m.UNIFORM_MANIFOLD, oracle, batch.pack(), ux)
    >>> type(umodel).__name__, type(umodel.gradient).__name__
    ('LocalModel', 'UT3Tangent')
    >>> print(umodel.batch)                                  # the frontend batch, packed
    t3toolbox.fitting.LeastSquaresBatch(kind='apply', order=(), packed, mode_sizes=(6, 7, 8), N=8)
```

<!-- PAIR t3toolbox/fitting.py -->
```text
    @property
    def batch(self):
        '''The batch (read-only; packed on the uniform layer).'''
=== NEW
    @property
    def batch(self):
        '''The batch (read-only): the frontend :py:class:`LeastSquaresBatch`, rebuilt from the backend model's,
        packed on the uniform layer with the frame's mode sizes; a batch of a user's own type as the backend model holds
        it.'''
```

<!-- PAIR t3toolbox/fitting.py -->
```text
    @property
    def residual(self):                          # r = z(X) - y: Y*, of the type of z (the oracle's optional output)
=== NEW
    @property
    def residual(self):                          # r = z(X) - y: Y*, of the type of z (the oracle's optional output):
                                                 #   for the probe kind on a uniform point a PackedVectors of the
                                                 #   frame's mode sizes, its padding zero; else as the backend gives it
```

<!-- PAIR t3toolbox/fitting.py -->
```text
    ) -> typ.Any:   # J p = J(Π p): Y*, of the type of z with p's stack K
=== NEW
    ) -> typ.Any:   # J p = J(Π p): Y*, of the type of z with p's stack K; a PackedVectors for the probe kind on a
                    #   uniform point
```

`local_model`'s paragraph:

<!-- PAIR t3toolbox/fitting.py -->
```text
    It checks the batch (``batch.check``, when the batch has it), packs it for a uniform ``x``, and in safe
    mode checks a ``frame`` the caller gives
=== NEW
    It takes the batch in the point's form (a frontend :py:class:`LeastSquaresBatch`, ragged for a ragged ``x``, packed
    with :py:meth:`LeastSquaresBatch.pack` for a uniform one, of its mode sizes and ``N``; a batch of a user's own type
    passes with its arrays unread), checks it structurally before any work (``batch.check``), and in safe
    mode checks a ``frame`` the caller gives
```

`prepare_batch`'s docstring is §3's.

### 4.4 `t3toolbox/optimizers.py`

<!-- PAIR t3toolbox/optimizers.py -->
```text
of data (e.g. :py:class:`~t3toolbox.fitting.LeastSquaresBatch`) and the start. This layer (1) checks the batch
(``batch.check`` on a ragged batch, when the batch has it; structural, before any work), (2) maps the
geometry to the backend one and reduces ``x0`` to minimal ranks (a manifold geometry; always on the uniform layer),
(3) packs the batch for a uniform ``x0``, (4) calls the backend optimizer on the raw cores, and (5) re-wraps the
result.
=== NEW
of data (e.g. :py:class:`~t3toolbox.fitting.LeastSquaresBatch`) and the start. This layer (1) takes the batch in
``x0``'s form (ragged for a ``TuckerTensorTrain``, packed once with :py:meth:`~t3toolbox.fitting.LeastSquaresBatch.pack`
for a ``UniformTuckerTensorTrain``, of its mode sizes and ``N``) and checks it (``batch.check``, structural, before any
work), (2) maps the geometry to the backend one and reduces ``x0`` to minimal ranks (a manifold geometry; always on the
uniform layer), (3) hands the backend the batch's ``.data``, (4) calls the backend optimizer on the raw cores, and (5)
re-wraps the result.
```

<!-- PAIR t3toolbox/optimizers.py -->
```text
    batch:     typ.Any       # the batch the backend takes (packed on the uniform layer)
=== NEW
    batch:     typ.Any       # the batch the backend takes: the frontend batch's .data (packed on the uniform layer)
```

<!-- PAIR t3toolbox/optimizers.py -->
```text
    """The frontend's work before a backend optimizer: the layer check, the batch check (structural, before any
    work), x0's reduction to minimal ranks, the backend geometry, the batch packed for a uniform x0 (the reduction
    keeps the packed width N, so packing at the given x0 is packing at the reduced one)."""
=== NEW
    """The frontend's work before a backend optimizer: the layer check, the batch's form, mode sizes and ``N`` against
    x0 and its check (structural, before any work: :py:func:`~t3toolbox.fitting.prepare_batch`), x0's reduction to
    minimal ranks (which keeps the padded width N), the backend geometry, and the batch's ``.data``."""
```

<!-- PAIR t3toolbox/optimizers.py -->
```text
    """Each batch a user's draw returns is compared with the full batch, its kind and its jet shape (structural, two
    tuples per draw: a draw of another kind or order would fit another objective), and for a uniform x0 packed (not
    re-checked each step)."""
=== NEW
    """Each batch a user's draw returns is handed over as its ``.data``, after its form, mode sizes and ``N`` against
    x0 (:py:func:`~t3toolbox.fitting.prepare_batch` with ``check=False``: two tuples per draw, no check of its arrays
    each step) and its kind and jet shape against the full batch's (a draw of another kind or order would fit another
    objective). Nothing is packed: a draw returns batches in x0's form (``batch.take(...)`` of a packed batch is
    one)."""
```

<!-- PAIR t3toolbox/optimizers.py -->
```text
    batch's kind and jet shape, checked on each draw (another raises a ``ValueError``); ragged, it is packed for a
    uniform ``x0``. See :py:func:`t3toolbox.backend.optimizers.mc_sgd`."""
=== NEW
    batch's kind and jet shape and in ``x0``'s form (packed for a uniform ``x0``: ``batch.take(...)`` of the packed
    batch), checked on each draw (another kind or order raises a ``ValueError``, another form a ``TypeError``). See
    :py:func:`t3toolbox.backend.optimizers.mc_sgd`."""
```

<!-- PAIR t3toolbox/optimizers.py -->
```text
    overrides ``verbose``. Works on both the ragged and uniform layers (``batch`` and ``val_batch`` are packed for a
    uniform ``x0``).
=== NEW
    overrides ``verbose``. Works on both the ragged and uniform layers (``batch`` and ``val_batch`` in ``x0``'s form:
    packed with ``LeastSquaresBatch.pack`` for a uniform ``x0``).
```

<!-- PAIR t3toolbox/optimizers.py -->
```text
    ...                                     LeastSquaresBatch('apply', (), ww, b), x0, max_newton=30)
=== NEW
    ...                                     LeastSquaresBatch('apply', (), ww, b).pack(), x0, max_newton=30)
```

<!-- PAIR t3toolbox/optimizers.py -->
```text
    if val_batch is not None:                        # checked (structural, before any work) and packed for a uniform x0
=== NEW
    if val_batch is not None:                        # in x0's form and checked (structural, before any work)
```

The translation (`_old_fit`'s docstring: the sentence on old packed data extended to the sample; the new
`_old_sample_ragged`'s docstring is `k4/proto_edit_r1.py`'s):

<!-- PAIR t3toolbox/optimizers.py -->
```text
    derivatives' coordinates), and a plain kind's is ``None``. An old probe dataset given as one array (the uniform
    layer took one) is first unpacked to its modes.
=== NEW
    derivatives' coordinates), and a plain kind's is ``None``. An old probe dataset given as one array (the uniform
    layer took one) is first unpacked to its modes, and so is an old packed sample on a uniform point (one input-jet
    array, either array of ``(ww, pp)``; :py:func:`_old_sample_ragged`), whose width must be the uniform point's
    ``N``, as in 2026.5.0; on a ragged point a packed sample is refused in the old form's words. The
    batch is the frontend's; :py:func:`_translate` packs it at ``x0.N`` for a uniform ``x0``, the validation batch and
    each old draw's batch too.
```

### 4.5 `t3toolbox/backend/fitting.py`

<!-- PAIR t3toolbox/backend/fitting.py -->
```text
    The arrays are checked against a model by :py:meth:`check`, which the frontend calls where a batch enters, never by
=== NEW
    The frontend has its own class of this name, :py:class:`t3toolbox.fitting.LeastSquaresBatch`, whose packed per-mode
    members are ``PackedVectors``; it hands this class its ``.data``. This class's ``repr`` names its module.

    The arrays are checked against a model by :py:meth:`check`, which the frontend calls where a batch enters, never by
```

`__repr__` (new): `'''The kind, the jet shape and the form, never the arrays: t3toolbox.backend.fitting.LeastSquaresBatch(kind='apply', order=(), ragged).'''`; the frontend's: `'''The kind, the jet shape, the form and, packed, the mode sizes and N, never the arrays.'''`.

### 4.6 `t3toolbox/__init__.py`

<!-- PAIR t3toolbox/__init__.py -->
```text
This package root re-exports the **frontend** surface: the tensor classes (ragged and uniform),
the frame/variations/tangent classes, the geometry singletons, the local model (``local_model``, ``LocalModel``, the
least-squares ``LeastSquaresOracle`` and ``LeastSquaresBatch``), and the optimizers.
=== NEW
This package root re-exports the **frontend** surface: the tensor classes (ragged and uniform) and the uniform layer's
per-mode object ``PackedVectors``, the frame/variations/tangent classes, the geometry singletons, the local model
(``local_model``, ``LocalModel``, the least-squares ``LeastSquaresOracle`` and the frontend ``LeastSquaresBatch``), and
the optimizers.
```

### 4.7 `PackedVectors.allclose`, `corewise_equal` (part A; decision 117)

<!-- DOC t3toolbox/uniform_tucker_tensor_train.py::PackedVectors.allclose -->
```text
Whether what the two objects REPRESENT is numerically equal: their real parts, all modes together,
``||self - other|| <= atol + rtol * max(||self||, ||other||)`` over the real slots (the library's other
``allclose``), **one verdict for the whole object, its stacks included** (the class cannot tell a stack of base
points from the sample or jet axes, so it gives no verdict per stack element, as a
``UniformTuckerTensorTrain``'s does). The padding and the packed width ``N`` are not read. It returns a boolean
of shape ``()``, numpy or jax as the arrays are, and runs under ``jax.jit``; reduce it with ``bool(...)``.
Structural mismatches raise, as for a ``UniformTuckerTensorTrain``: ``other`` not a ``PackedVectors``
(``TypeError``), other mode sizes, or arrays whose shapes differ but in ``N`` (``ValueError``). ``rtol=None`` is
the ambient jax-aware default (:py:func:`t3toolbox.safety.comparison_rtol`), ``atol=None`` zero. The bitwise
check is :py:meth:`corewise_equal`; ``==`` is not defined.

>>> import numpy as np
>>> from t3toolbox import PackedVectors
>>> y = [np.ones((3, 4)), np.ones((3, 5))]
>>> a, b = PackedVectors.pack(y), PackedVectors.pack(y, N=8)      # the same vectors, padded to 5 and to 8
>>> print(bool(a.allclose(b)), a.corewise_equal(b))
True False
>>> a.allclose(PackedVectors.pack([np.ones((3, 4)), np.ones((3, 6))]))   # doctest: +IGNORE_EXCEPTION_DETAIL
Traceback (most recent call last):
    ...
ValueError: PackedVectors.allclose: other has the mode sizes (4, 6), where this has (4, 5)
```

<!-- DOC t3toolbox/uniform_tucker_tensor_train.py::PackedVectors.corewise_equal -->
```text
Bitwise equality of the REPRESENTATIONS: the same mode sizes and bitwise-equal arrays, the padding included.
A Python ``bool``, ``False`` on any mismatch (another type among them), never raises, as
``UniformTuckerTensorTrain.corewise_equal`` (eager: it reads the values). For what the objects represent use
:py:meth:`allclose`.
```

### 4.8 Pages (the definitional lines K4 makes false; the narrative rewrite stays P19's)

<!-- PAIR docs/uniform_equivalence_contract.md -->
```text
drop-in "faster ragged" for one-off/interactive use. The user-facing ops (frontend methods included, by
delegation) mirror; the fitting **split-seam** `*_from_sweep` hooks are packed-only (the loop's natural
mode). A backend user gets full parity via the mirroring ops plus the exposed `pack_vectors` /
=== NEW
drop-in "faster ragged" for one-off/interactive use. The backend's uniform functions mirror; the uniform
**frontend** takes and returns the packed form only, as a `PackedVectors` that carries the mode sizes
(`UniformTuckerTensorTrain.probe` takes and returns one; `.unpack()` is the ragged form); the fitting
**split-seam** `*_from_sweep` hooks are packed-only (the loop's natural mode). A backend user gets full
parity via the mirroring ops plus the exposed `pack_vectors` /
```

<!-- PAIR docs/glossary.md -->
```text
  `(d,) + … + (N,)` zero-padded array instead of a length-`d` list; uniform ops return the form they were given.
=== NEW
  `(d,) + … + (N,)` zero-padded array instead of a length-`d` list; the uniform backend's functions return the form
  they were given, the uniform frontend takes and returns a `PackedVectors` (the array with its mode sizes).
```

`docs/entries_apply_probe.md`: §5.

### 4.9 The text scan (`k4/text_scan.py`, record `k4/text_scan_2b4965ae.txt`: 104 lines)

Every line that names what K4 removes or changes, by family, and what each becomes:

| where | family | lines | becomes |
|---|---|---|---|
| `uniform_tucker_tensor_train.py` | REMOVED 18 (`_check_sample`, `_as_index` calls and the definition), EITHER 12 (the "or packed" signature comments), MIRROR 3, AUTOPACK 4 ("a nested list is converted") | 37 | §1's signatures; §4.1's docstrings; the calls replaced by `_require_packed` / `_require_index_array` (§3.2); the definition deleted |
| `uniform_manifold.py` | REMOVED 8, EITHER 6, MIRROR 1, AUTOPACK 2 | 17 | §1, §4.2 |
| `fitting.py` | REMOVED 2 (`_is_packed`), AUTOPACK 3, BATCHTIER 1 | 6 | §3 (`prepare_batch`), §4.3 |
| `optimizers.py` | AUTOPACK 4 | 4 | §4.4 |
| `tucker_tensor_train.py` | REMOVED 1 (`_as_index`'s definition) | 1 | deleted |
| `docs/uniform_equivalence_contract.md`, `docs/glossary.md` | MIRROR 2 | 2 | §4.8 (the section's heading, "packedness mirror", stays: it describes the backend until K5; P19 rewrites it) |
| `backend/ut3_sampling.py` (18), `utv_sampling.py` (9), `ut3_operations.py` (2), `packing.py` (1), `jets.py` (5), `common.py` (1), `data_preparation.py` (1) | EITHER, MIRROR, AUTOPACK | 37 | **unchanged in K4**: they describe the uniform backend, which still mirrors and packs until K5 (the twins, `pack_if_ragged`), or a function parametric over the forms by design (`RaggedOrPacked`: `affine_jet`, `probe_data_metric`, `common`'s `TypeVar`, `ut3_unscale_coordinates`' packed scales) |

### 4.10 Run on the prototype

`k4/proto_edit_r3.py` adds to the prototype what the texts' doctests need beyond `_r2`: `PackedVectors.allclose` and
`corewise_equal`. `k4/prose4_apply.py TREE` pastes §4 (and §2's, §3's class docstrings are the prototype's own). With
both, the module doctests of `uniform_tucker_tensor_train`, `uniform_manifold`, `fitting`, `optimizers`,
`backend/fitting` and `__init__` pass (34 passed: `pytest --doctest-modules` on the six modules); the pages
`uniform_equivalence_contract.md` and `glossary.md` pass with §4.8 applied, and §5's passage passes as its draft
(`drafts/doc_uniform_entries.txt`, 35 examples; it is pasted into the page by the build). On a pristine `git archive
HEAD` copy every `PAIR` applies once and every `DOC` target exists but §4.7's two new methods (pasted with their code),
the files parse, and no new line passes 120 columns.

---

## 5. The ways of asking for entries, on the uniform layer (the page passage, in full)

In `docs/entries_apply_probe.md`, the paragraph after the ragged doctest block (`:141-144`) keeps its first two
sentences; its last sentence ("`UniformTuckerTensorTrain.entries` describes the form the uniform class takes on its own
method.") is replaced by the passage below, a heading of its own level under "The ways of asking for entries".
**As built (part R, R-D5; noted by part R's closer):** the four lines of the passage that pass 120 columns are re-wrapped
by decision 126's rule (`k4/steps/stepR4.py`): the paragraph line "not from the padded `N`. A list of `d` integers ..."
wrapped; the two exception lines cut to `...` after the form they name (`IGNORE_EXCEPTION_DETAIL`); the bool example's
call continued on a `...` line. The words are these:

````markdown
##### On the uniform layer

A `UniformTuckerTensorTrain` and a `UT3Tangent` take the index packed: one integer array of shape `(d,) + W`, row `m`
the coordinates in mode `m`, the array `np.stack(index)` makes of numpy's multi-index. `pack_index` of
`t3toolbox.backend.packing` makes the same array after checking the members (an integer dtype that is not bool, one
shape `W`). The result is the ragged method's at `tuple(index)`: shape `W` (`W + C` on a stack), equal to
`x.to_dense()[tuple(index)]`. A tuple or a list is refused there with a `TypeError` naming `pack_index` (the
multi-index is the ragged layer's form; a per-mode argument of the uniform layer is one array); a bool array is refused
by the sampling engine with a `ValueError` (its dtype). numpy's open grid (`np.ix_`) is broadcast first, then packed,
as on the ragged layer. An index has no edge, so
nothing is padded and it is a bare array, not a `PackedVectors`; a negative coordinate counts from its mode's own size,
not from the padded `N`. A list of `d` integers is refused like a tuple (the ragged layer takes it; here it is the commonest slip); `np.array((True, 0, 1))` is numpy's own conversion to `int64`, made before the library sees it, so its bool is read as 1. In a fit, the batch packs its index once: `LeastSquaresBatch('entries', (), index, y).pack()`.

```python
>>> import numpy as np
>>> import t3toolbox as t3t
>>> from t3toolbox.backend.packing import pack_index
>>> np.random.seed(0)
>>> x = t3t.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
>>> ux = t3t.UniformTuckerTensorTrain.from_t3(x)
>>> X = x.to_dense()                                        # dense ground truth, for checking only
>>> print(bool(np.isclose(ux.entries(np.array([3, 1, 2])), X[3, 1, 2])))     # one entry: one array of d integers
True
>>> idx = (np.array([3, 0, 2, 3]), np.array([1, 4, 4, 0]), np.array([2, 5, 0, 1]))   # numpy's multi-index, W = (4,)
>>> packed = pack_index(idx)                                           # one array, (d,) + W
>>> print(packed.shape, bool(np.allclose(ux.entries(packed), X[idx])))
(3, 4) True
>>> print(bool(np.array_equal(np.stack(idx), packed)))                 # what np.stack gives, the members checked
True
>>> print(bool(np.allclose(ux.entries(packed), x.entries(tuple(packed)))))   # the ragged method at tuple(index)
True
>>> rows, cols = np.meshgrid([0, 2], [1, 3, 4], indexing='ij')         # a 2 x 3 grid in modes 0 and 1, W = (2, 3)
>>> grid = np.stack([rows, cols, np.full((2, 3), 5)])                  # (d,) + W = (3, 2, 3)
>>> print(ux.entries(grid).shape, bool(np.allclose(ux.entries(grid), X[tuple(grid)])))
(2, 3) True
>>> flat = np.array([7, 30, 119])                                       # positions in X.ravel()
>>> print(bool(np.allclose(ux.entries(np.stack(np.unravel_index(flat, x.shape))), X.ravel()[flat])))
True
>>> above = pack_index(np.nonzero(X > 1.0))                            # numpy's makers give the ragged form: pack it
>>> print(bool(np.allclose(ux.entries(above), X[X > 1.0])))
True
>>> open_grid = np.ix_([0, 2], [1, 3, 4], [5])                         # an open grid: broadcast, then packed
>>> full = np.stack(np.broadcast_arrays(*open_grid))                   # (d,) + W = (3, 2, 3, 1)
>>> print(ux.entries(full).shape, bool(np.allclose(ux.entries(full), X[open_grid])))
(2, 3, 1) True
>>> print(bool(np.isclose(ux.entries(np.array([-1, 0, 0])), X[3, 0, 0])))     # -1 counts from N_0 = 4, not the padded N
True
>>> ux.entries(idx)                                                    # doctest: +IGNORE_EXCEPTION_DETAIL
Traceback (most recent call last):
    ...
TypeError: UniformTuckerTensorTrain.entries: index is one integer array of shape (d,)+W on the uniform layer; got a tuple (ragged); ...
>>> ux.entries([3, 1, 2])                                               # doctest: +IGNORE_EXCEPTION_DETAIL
Traceback (most recent call last):
    ...
TypeError: UniformTuckerTensorTrain.entries: index is one integer array of shape (d,)+W on the uniform layer; got a list (ragged); ...
>>> print(np.array((True, 0, 1)).dtype, bool(np.isclose(ux.entries(np.array((True, 0, 1))), X[1, 0, 1])))   # numpy's int64
int64 True
>>> ux.entries(packed.astype(bool))                                    # doctest: +IGNORE_EXCEPTION_DETAIL
Traceback (most recent call last):
    ...
ValueError: sampling_variables: the entries index must be an integer array; got dtype bool
>>> xs = t3t.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=(2,))   # a stack C = (2,)
>>> zs = t3t.UniformTuckerTensorTrain.from_t3(xs).entries(packed)
>>> print(zs.shape, bool(np.allclose(zs, np.moveaxis(xs.to_dense()[(slice(None),) + idx], 0, -1))))     # W + C
(4, 2) True
>>> v = t3t.UNIFORM_COREWISE.randn(t3t.UNIFORM_MANIFOLD.frame(ux))    # a uniform tangent takes the same index
>>> print(bool(np.allclose(v.entries(packed), v.to_dense()[idx])))
True
>>> batch = t3t.LeastSquaresBatch('entries', (), idx, X[idx]).pack()   # a fit: the batch packs its index once
>>> print(type(batch.sample).__name__, batch.sample.shape)
ndarray (3, 4)

```
````

Run on the prototype (`drafts/doc_uniform_entries.txt`, 35 examples, all pass; revision 1 adds the list, `np.unravel_index` and numpy's bool conversion: review r1 F11; revision 3 the open grid and the stack's values against the dense tensor: the second reviewer's P-6). `UniformTuckerTensorTrain.entries`'
docstring keeps the one-entry example and the refusal of the tuple, with a pointer here (§4 (a)).

---

## 6. `adam` on a manifold geometry: allowed, ill-advised and unsupported (part R; decision 125)

The maintainer (decision 125): "I don't think adam actually makes sense on the manifold because the entries of the
representation have no meaning there. ... I recommend we allow the user to use adam on the manifold if they want to (for
whatever reason, perhaps experimentation), but warn them that it is ill-advised and un-supported." The library already
allows it with a `RuntimeWarning` (`t3toolbox/optimizers.py:402`, since 2026.2.0); these blocks give the warning, the
docstring, the page and the glossary the maintainer's words. Run: the warning's new text and the test row below on a
scratch copy of `HEAD` (the test passes; one `RuntimeWarning` per call, attributed to the caller's line by
`stacklevel=3`, as today: `adam` → the `_translates` wrapper → the caller).

The warning (`adam`'s body; `stacklevel=3` kept: the frame above `adam` is always the `_translates` wrapper):

<!-- PAIR t3toolbox/optimizers.py -->
```text
        warnings.warn("adam on a MANIFOLD geometry: Adam's per-coordinate moments live in the core "
                      "coordinates, which are gauge-dependent, so the iterates depend on the backend / "
                      "representation (measured ~1e-2 between numpy, jax and uniform). It runs, but COREWISE "
                      "is the intended geometry for adam; mc_sgd / newton_cg are the gauge-invariant "
                      "manifold optimizers.", RuntimeWarning, stacklevel=3)
=== NEW
        warnings.warn("adam on a manifold geometry is ill-advised and unsupported. Adam's per-coordinate moments "
                      "are taken over the entries of the core representation, which have no meaning on the "
                      "manifold: they depend on the gauge, and the moments are carried from one tangent space to the "
                      "next without transport. So its iterates depend on the backend, the representation and "
                      "rounding, and are not reproducible (from the second step the frame is fixed only up to a "
                      "rotation that rounding chooses). It runs, for experimentation; use COREWISE for adam, and "
                      "mc_sgd or newton_cg on a manifold geometry.", RuntimeWarning, stacklevel=3)
```

`adam`'s docstring (its first sentence; the rest as today):

<!-- PAIR t3toolbox/optimizers.py -->
```text
    """Adam over the cores -- the dependency-free first-order method for the corewise geometry. Ragged or
    uniform ``x0`` (see :py:func:`gradient_descent`); the minibatch rule as in :py:func:`mc_sgd`. See
    :py:func:`t3toolbox.backend.optimizers.adam`."""
=== NEW
    """Adam over the cores -- the dependency-free first-order method for the corewise geometry, the one it is
    supported on. On a manifold geometry it runs with a ``RuntimeWarning``: ill-advised and unsupported (its moments
    are taken over the core entries, which depend on the gauge). Ragged or uniform ``x0`` (see
    :py:func:`gradient_descent`); the minibatch rule as in :py:func:`mc_sgd`. See
    :py:func:`t3toolbox.backend.optimizers.adam`."""
```

The backend's `adam` (`backend/optimizers.py:1305`): **a sentence, no warning.** The backend cannot tell a manifold
geometry from a corewise one without a T3-specific import (the module imports none, by design) or a new member of the
geometry protocol; the protocol's members that differ (`zero_point_frame`, `cone_hint`: defined on the manifold
geometries, `None` or absent on the corewise ones) mean something else, and reading the geometry's kind off them would
be a guess. The backend has no safe mode either (it gives checkers, not guarantees). Recommended:

<!-- PAIR t3toolbox/backend/optimizers.py -->
```text
    """Adam over the cores -- the dependency-free first-order method for the **corewise** geometry. The
=== NEW
    """Adam over the cores -- the dependency-free first-order method for the **corewise** geometry, the one it is
    supported on (on a manifold geometry it runs, ill-advised and unsupported: its moments are taken over the core
    entries, which depend on the gauge; the frontend warns, this function does not). The
```

The page (`docs/fitting_and_optimization.md`), the optimizers' list and, after the table of the two geometries, one
sentence:

<!-- PAIR docs/fitting_and_optimization.md -->
```text
  stochastic), `adam` (corewise first-order), `newton_cg` (inexact Riemannian, 2nd-order). All return
=== NEW
  stochastic), `adam` (corewise first-order; on a manifold geometry it runs with a warning, ill-advised and
  unsupported), `newton_cg` (inexact Riemannian, 2nd-order). All return
```

<!-- PAIR docs/fitting_and_optimization.md -->
```text
| pairs with | `newton_cg`, `mc_sgd` (the gauged `H` is PD) | `adam`, scipy/optax bridges (the corewise `H` is gauge-singular) |
=== NEW
| pairs with | `newton_cg`, `mc_sgd` (the gauged `H` is PD) | `adam`, scipy/optax bridges (the corewise `H` is gauge-singular) |

`adam` belongs to the corewise geometry. On a manifold geometry it runs, with a warning that it is ill-advised and
unsupported: its per-coordinate moments are taken over the entries of the core representation, which depend on the
gauge and have no meaning on the manifold.
```

The glossary (`docs/glossary.md:482`):

<!-- PAIR docs/glossary.md -->
```text
- **`adam`**. Adam over the cores, for the corewise geometry; on `MANIFOLD` it runs but warns, since its moments are
  gauge-dependent. [Drive a library optimizer](fitting_and_optimization.md#21-drive-a-library-optimizer-the-common-case)
=== NEW
- **`adam`**. Adam over the cores, for the corewise geometry; on a manifold geometry it runs with a warning, ill-advised
  and unsupported, since its moments are taken over gauge-dependent core entries.
  [Drive a library optimizer](fitting_and_optimization.md#21-drive-a-library-optimizer-the-common-case)
```

**The scan** (`grep -rni adam` with `manifold`, `warn`, `gauge` over `docs/`, `docs/contributor/`, `examples/`, the
README, the quickstart, the library): the three places above, the warning and the two docstrings are every sentence that
speaks of adam and the geometries; `examples/fit_hilbert_from_probes_adam.py:17` and
`examples/fit_hilbert_from_entries_lbfgs.py:14` speak of adam on the corewise geometry (true, unchanged). No sentence
presents adam on a manifold geometry as a supported choice; the glossary's "it runs but warns" and the warning's "It
runs, but COREWISE is the intended geometry" were the softest, and are replaced.

**The test** (`tests/test_optimizers_frontend.py`, `TestReview20260822Frontend.test_adam_on_manifold_with_non_minimal_x0_runs_and_warns`;
the stable phrase is "ill-advised and unsupported"):

<!-- PAIR tests/test_optimizers_frontend.py -->
```text
        with self.assertWarns(RuntimeWarning):
            x_opt, stats = topt.adam(t3m.MANIFOLD, 'apply', self.ww, self.b, x0, np.random.default_rng(0),
=== NEW
        with self.assertWarnsRegex(RuntimeWarning, 'ill-advised and unsupported'):
            x_opt, stats = topt.adam(t3m.MANIFOLD, 'apply', self.ww, self.b, x0, np.random.default_rng(0),
```

(Its comment above, "adam-on-manifold warns (gauge-dependent moments)", becomes "adam on a manifold geometry warns that
it is ill-advised and unsupported (gauge-dependent moments)". No test pins an adam-on-manifold number: note §5.1 item 9.)

**For P19's upgrade notes:** `adam` on a manifold geometry is unsupported (it runs, with a warning that says so); its
iterates differ from 2026.5.0's at about 1e-3 after a few steps, as its warning in 2026.5.0 allowed (the iterates were
not reproducible there either).
