# K4's texts: the refusals, the signatures, the public docstrings

Revision 2 (decision 120: O3 closed as designed; the frontend batch's `unpack()` added, O9). Revision 1 (after `../K4_DESIGN_REVIEW_r1.md` and decision 117: O1 and O2 ruled yes; the answers in `../K4_DESIGN_RESPONSE_r1.md`). Revision 0: the K4 implementer, plan phase, 2026-12-02, on `2b4965ae`; the library is K3's `13439805`. Companion of
`../K4_DESIGN_NOTE.md`. **Written in full:** §0 (every refusal K4 adds or changes, with its exact words), §1 (every
signature K4 writes or changes, as it will stand), §2 (`PackedVectors`), §3 (the frontend `LeastSquaresBatch`), §5 (the
uniform passage of the ways of asking for entries). **Listed precisely, to be written in full before the build** (a
successor's first task, reviewed before any library line changes, K1's and K3's practice): §4 (the uniform methods'
docstrings and the other texts that change). The doctests of §2, §3 and §5 were run on the measuring prototype
(`proto_edit.py`; `drafts/`); outputs pasted, not written by hand. No text names a slice, a part or a design row.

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
| P9 | `allclose(other)` of other mode sizes, or of arrays whose shapes differ but in `N` | `ValueError` | `PackedVectors.allclose: other has the mode sizes (4, 5, 5), where this has (4, 5, 6)` / `... other's array has shape (3, 8, 6) but its width, where this has (3, 7, 6)` (`corewise_equal` returns `False` on any mismatch, never raises) |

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
| U3 | anything else | `TypeError` | `<who>: <name> is a PackedVectors, the packed array with the mode sizes it was packed from; got a <type>; make it with PackedVectors.pack(<name>, N=<N>)` |
| U4 | `mode_sizes != shape` | `ValueError` | `<who>: <name> has the mode sizes (4, 5, 5), where <noun> has the shape (4, 5, 6); data of other widths are not data of <noun>` |
| U5 | `N` (the array's last axis) `!=` the object's `N` | `ValueError` | `<who>: <name> is packed to N = 8, where <noun> is padded to N = 6; repack it with PackedVectors.pack(<name>.unpack(), N=6)` |
| U7 | an object with no edge (`c` of `apply_corewise_transpose`, `entries_corewise_transpose`, the apply and entries Hessians, `UT3Tangent.apply_transpose`, `entries_transpose`) given as a `PackedVectors` | `TypeError` | `<who>: c is one array (it has no mode axis); got a PackedVectors; its .array is the packed array` |
| U6 | `scales` (`unscale_coordinates`) of a `PackedVectors` whose array is not `(d, N)` | `ValueError` | `UniformTuckerTensorTrain.unscale_coordinates: scales has shape (3, 7, 6); one scale per coordinate, packed (d, N)` |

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
| B7u | `unpack` on a ragged batch (or one with no per-mode member) | `TypeError` | `t3toolbox.fitting.LeastSquaresBatch.unpack: this batch is ragged already` |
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
| T1 | an old packed sample (input jets one array; either array of `(ww, pp)`; a packed `val_sample`; a packed array an old draw returns) whose last axis is not the uniform point's `N` | `ValueError` | `<who>: the old call form's packed sample has the width 8, where the uniform point is padded to N = 6` |

An old packed sample of the point's `N` is unpacked with the point's `shape` and runs, with the numbers of 2026.5.0 (the engine refused another width in 2026.5.0 and before K4, with its own words; T1 keeps the refusal, in the translation's words, before any work).

### Unchanged, measured (for the record of what a user meets)

- The ragged frontend given a `PackedVectors` (`x.probe(pv)`, `x.apply(pv)`, `T3Tangent.probe(pv)`, ...): K3's
  refusal, a `TypeError` from `packing.check_vectors`: `vectors must be a tuple or a list of 3 arrays, one per mode,
  ...; for one packed array use packing.unpack_vectors(packed, mode_sizes); got a PackedVectors`. `x.entries(pv)`:
  `TypeError` naming `tuple(index)`, `got a PackedVectors`. (Open point O5 of the note: name `.unpack()` for a
  `PackedVectors`.)
- `x.unscale_coordinates(pv)` (ragged): `ValueError: scales must be a tuple or a list with one array per mode ...; got
  a PackedVectors` (a wrong container as a `ValueError`: `check_coordinate_scales`, K6's helper; note §9).

---

## 1. Every signature K4 writes or changes, as it will stand

No alias; the exact type written out; `typ.Any` nowhere K4 writes. `uniform_manifold.py` has
`from __future__ import annotations`, so `ut3.PackedVectors` is written there; `uniform_tucker_tensor_train.py`
writes `PackedVectors` (defined above its first user) and `'PackedVectors'` in its own methods.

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
    ) -> bool:                                     # the real parts close (one norm-relative test over all modes);
                                                   #   the padding and N not read; other mode sizes raise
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
    instead.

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
    ValueError: UniformTuckerTensorTrain.probe: ww has the mode sizes (4, 5, 5), where this tensor has the shape (4, 5, 6) ...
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

`allclose`, `corewise_equal` (ruled, decision 117; the reviewer's detail: different mode sizes raise):

```python
        """Whether what the two objects REPRESENT is numerically equal: the real parts of all modes,
        ``||self - other|| <= atol + rtol * max(||self||, ||other||)`` over the real slots (the library's other
        ``allclose``); the padding and the packed width ``N`` are not read. Structural mismatches raise, as for a
        ``UniformTuckerTensorTrain``: ``other`` not a ``PackedVectors`` (``TypeError``), other mode sizes or arrays of
        other shapes but in ``N`` (``ValueError``). ``rtol=None`` is the ambient jax-aware default
        (:py:func:`t3toolbox.safety.comparison_rtol`), ``atol=None`` zero. The bitwise check is
        :py:meth:`corewise_equal`; ``==`` is not defined."""

        """Bitwise equality of the REPRESENTATIONS: the same mode sizes and bitwise-equal arrays, the padding
        included. ``False`` on any mismatch (another type among them), never raises. For what the objects represent use
        :py:meth:`allclose`."""
```

(Their doctests are written with the other listed texts, before the build.)

The module's `__all__` gains `'PackedVectors'` (first); the module docstring gains one sentence after its first
paragraph: "Its per-mode objects (the samples and the outputs of sampling, a fit's probe data) are
:py:class:`PackedVectors`: one packed array with the mode sizes it was packed from." `t3toolbox/__init__.py` imports
and exports `PackedVectors` beside `UniformTuckerTensorTrain` (its `__all__`, after `'UniformTuckerTensorTrain'`), and
its module docstring's list of the uniform classes names it.

The pytree registration, beside the `UniformTuckerTensorTrain`'s, with its comment:

```python
    # PackedVectors as a jax pytree: the array is the (traced) child; the mode sizes, a tuple of Python ints, are the
    # static aux_data (value-hashed: two objects of the same sizes are one compilation key, so a fit that draws a new
    # sample of the same sizes each step does not recompile).
    jax.tree_util.register_pytree_node(
        PackedVectors,
        lambda v: ((v.array,), v.mode_sizes),
        lambda aux, children: PackedVectors(children[0], aux),
    )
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
    probe and apply, the probe kind's ``y`` and full weight) are :py:class:`~t3toolbox.uniform_tucker_tensor_train.PackedVectors`,
    which carry the mode sizes they were packed from, so a packed batch is checked against a point where it enters.
    Apply's and entries' data, the entries index (one integer array ``(d,) + W`` when packed) and the block weight have no
    edge and are bare arrays. :py:attr:`data` is the backend batch of the same fields, what the frontend hands the
    backend (a ``PackedVectors`` as its ``.array``).

    Make it ragged, from tuples or lists of ``d`` arrays, and pack it once with :py:meth:`pack` for a uniform point;
    :py:meth:`unpack` is the way back.
    Made with packed members (``PackedVectors(y_array, (4, 5, 6))``), it checks that they agree in their mode sizes and
    their width. Checked when it is made, always (structural): the kind and the order; each member in a form its field
    has; the per-mode members in one form. A registered jax pytree: the members are its children (a ``PackedVectors``
    with its mode sizes static), the kind and the order static; it is checked again when jax rebuilds it.

    Every frontend entry (:py:func:`local_model`, the optimizers, a validation batch, the batch a draw returns) takes this
    class, and refuses the backend's: a ragged point a ragged batch, a uniform point a packed batch of its mode sizes
    and its ``N``. A batch of a user's own type passes with its arrays unread; its ``check``, if it has one, is called
    where it enters. ``==`` is not defined (compare the fields you mean).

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
    ValueError: t3toolbox.fitting.LeastSquaresBatch: the data y has the mode sizes (4, 5, 5), where the sample has (4, 5, 6)
    """
```

`data`: `"""The backend batch (:py:class:`t3toolbox.backend.fitting.LeastSquaresBatch`) of the same fields, each
PackedVectors as its array: what the frontend hands the backend, and what an oracle receives."""`

`pack`:

```python
        """This batch packed for the uniform layer: the sample of probe and apply and a probe ``y`` and full weight as
        :py:class:`~t3toolbox.uniform_tucker_tensor_train.PackedVectors` of the mode sizes they were given with, the
        entries index as one array ``(d,) + W``; the rest unchanged. ``N`` is the width, the largest mode size by
        default; a uniform point padded wider takes a batch packed to its ``N`` (``batch.pack(N=x.N)``). No tensor is
        needed. The packing is :py:func:`t3toolbox.backend.uniform_fitting.pack_batch`, whose refusals it shares, in its
        own words: ragged members of different mode sizes (the sample's, ``y``'s and the full weight's arrays, mode by
        mode, whose widths the padding would lose), a probe object whose modes differ before the edge, an ``N`` below a
        mode size: each a ``ValueError``. A batch packed already raises a ``TypeError``."""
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
        :py:meth:`pack` does on a packed one: one operation, one form in and the other out.

        >>> import numpy as np
        >>> from t3toolbox.fitting import LeastSquaresBatch
        >>> np.random.seed(0)
        >>> ww = [np.random.randn(5, N) for N in (4, 5, 6)]                  # W = (5,)
        >>> y = [np.random.randn(5, N) for N in (4, 5, 6)]
        >>> packed = LeastSquaresBatch('probe', (), ww, y).pack(N=8)
        >>> ragged = packed.unpack()                                       # the ragged batch: the widths from the mode sizes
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
    width (two static tuples); then, on both layers, it is checked whole (``batch.check(x.shape,
    stack_shape=x.stack_shape)``, a packed one on its members unpacked with its mode sizes: structural, before any work),
    unless ``check=False`` (a draw's batch, every step). It returns the batch's :py:attr:`~LeastSquaresBatch.data`, the
    backend batch. A backend ``LeastSquaresBatch`` is refused (its packed members carry no widths, so nothing could
    compare them); a batch of any other type, a user's own, passes with its arrays unread, its ``check`` called if it
    has one. The engine checks the packed form again on every call (the backend user's checks).'''
```

---

## 4. The other texts that change (listed; each to be written in full before the build)

Each with what changes; a docstring describes the tree it is in.

(a) **`UniformTuckerTensorTrain.entries`** (`uniform_tucker_tensor_train.py:405-427`): the index one integer array
`(d,)+W`; a tuple refused (naming `pack_index`); keep the one-entry example as `x.entries(np.array([3, 5, 7]))`; add
the many-entries example through `pack_index(idx)` and the refusal of the tuple; a pointer to
`docs/entries_apply_probe.md`, "The ways of asking for entries" (its uniform passage, §5). "(a nested list is
converted)" goes from the signature comment.

(b) **`apply`, `probe`** (`:429-490`): `ww` a `PackedVectors` of the tensor's mode sizes and `N`; `probe` returns a
`PackedVectors` (the sentence "**Mirrors** the sample's form..." replaced by "returns a PackedVectors of this tensor's
mode sizes, its padding zero"); examples pack `ww` once with `PackedVectors.pack(ww)` and compare `z.unpack()` with the
dense einsum; a `Raises` section (U1 to U5).

(c) **The corewise methods** (`:493-669`): `apply_corewise_transpose` (its example packs `ww`), `entries_corewise_transpose`,
`probe_corewise_transpose` (`c` a `PackedVectors`), `probe_corewise_tangent` ("Mirrors the sample's form, as
:py:meth:`probe`" becomes "returns a PackedVectors, as :py:meth:`probe`"), `probe_corewise_hessian`,
`apply_corewise_tangent`, `apply_corewise_hessian`, `entries_corewise_tangent`, `entries_corewise_hessian`: the
parameter comments of §1; one sentence each naming the forms ("``ww`` and ``c`` are PackedVectors of this tensor's mode
sizes; the index one array"); the transposes' `Raises` by reference to `probe`'s.

(d) **`unscale_coordinates`** (`:269-299`): `scales` a `PackedVectors` `(d, N)` of the tensor's mode sizes
(`PackedVectors.pack(scales, N=ux.N)` from the ragged scales given to `rescale_coordinates`); the sentence on
`check_coordinate_scales` replaced by the mode-size comparison and U6; the example packs the scales.

(e) **`UT3Tangent.probe`, `apply`, `entries`, `probe_transpose`, `apply_transpose`, `entries_transpose`**
(`uniform_manifold.py:551-714`): as (a) to (c); `probe`'s "**mirrors** the sample's form" sentence replaced; the
examples pack `ww` (and `c` in `probe_transpose`, whose adjoint identity is computed on `.unpack()` or on `.array`
against `.array`, the padding of both zero).

(f) **`t3toolbox/fitting.py`**: the module docstring's first paragraph (the batch: "a :py:class:`LeastSquaresBatch`,
ragged or packed with :py:meth:`LeastSquaresBatch.pack`"); `LocalModel`'s docstring, its uniform example
(`fitting.local_model(ut3m.UNIFORM_MANIFOLD, oracle, batch.pack(), ux)`; the residual a `PackedVectors`), the `batch`
property's text ("the frontend batch, rebuilt from the backend model's: packed on the uniform layer, with the frame's
mode sizes"), `residual` and `jacobian` (a `PackedVectors` for the probe kind on a uniform point); `local_model`'s
paragraph ("It checks the batch ..., packs it for a uniform x" becomes "takes a frontend batch in the point's form:
`prepare_batch`"); the import line's comment ("one class each, both tiers" goes: the oracle is one class for both
tiers, the batch one per tier).

(g) **`t3toolbox/optimizers.py`**: the module docstring's steps (1) to (5) ("(3) packs the batch for a uniform x0"
becomes "(1) takes the frontend batch in x0's form, checked where it enters, and hands the backend its .data"); `mc_sgd`
and `adam`'s paragraph on the draw ("a draw returns batches in x0's form: packed for a uniform x0,
`batch.take(...)`"), their parameter comments; `newton_cg`'s "(`batch` and `val_batch` are packed for a uniform x0)";
the doctest of `newton_cg` that fits a uniform `x0` (`LeastSquaresBatch('apply', (), ww, b).pack()`); `_frontend_draw`'s
docstring (a hand-over); `_old_fit`/`_translate`'s docstring ("for a uniform x0 the batch is packed at x0's N, the
validation batch and each old draw's batch too").

(h) **`t3toolbox/backend/fitting.py`**: the batch's class docstring gains one sentence ("The frontend has its own class
of this name, :py:class:`t3toolbox.fitting.LeastSquaresBatch`, of PackedVectors when packed; it hands this class its
.data"); the `Oracle` protocol's text in `backend/optimizers.py` (`:181-231`), if it says the frontend packs (to be read
at the build).

(i) **`t3toolbox/__init__.py`**: the module docstring's list of what the top level exports (the uniform classes, and the
batch now the frontend's).

(j) **The uniform frontend module docstring** (`uniform_tucker_tensor_train.py:5-14`): §2's sentence.

(k) **Pages** (§6 of the note): `docs/entries_apply_probe.md` (§5 below), `docs/sharing.md` (its uniform doctest),
`docs/fitting_and_optimization.md` (its uniform examples and the sentences on packing), and whatever else the
prototype's page run shows (the note's §2.4).

---

## 5. The ways of asking for entries, on the uniform layer (the page passage, in full)

In `docs/entries_apply_probe.md`, the paragraph after the ragged doctest block (`:141-144`) keeps its first two
sentences; its last sentence ("`UniformTuckerTensorTrain.entries` describes the form the uniform class takes on its own
method.") is replaced by the passage below, a heading of its own level under "The ways of asking for entries":

````markdown
##### On the uniform layer

A `UniformTuckerTensorTrain` and a `UT3Tangent` take the index packed: one integer array of shape `(d,) + W`, row `m`
the coordinates in mode `m`, the array `np.stack(index)` makes of numpy's multi-index. `pack_index` of
`t3toolbox.backend.packing` makes the same array after checking the members (an integer dtype that is not bool, one
shape `W`). The result is the ragged method's at `tuple(index)`: shape `W` (`W + C` on a stack), equal to
`x.to_dense()[tuple(index)]`. A tuple or a list is refused there, naming `pack_index` (the multi-index is the ragged
layer's form; a per-mode argument of the uniform layer is one array), and so is a bool array. An index has no edge, so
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
>>> print(t3t.UniformTuckerTensorTrain.from_t3(xs).entries(packed).shape)                  # W + C
(4, 2)
>>> v = t3t.UNIFORM_COREWISE.randn(t3t.UNIFORM_MANIFOLD.frame(ux))    # a uniform tangent takes the same index
>>> print(bool(np.allclose(v.entries(packed), v.to_dense()[idx])))
True
>>> batch = t3t.LeastSquaresBatch('entries', (), idx, X[idx]).pack()   # a fit: the batch packs its index once
>>> print(type(batch.sample).__name__, batch.sample.shape)
ndarray (3, 4)

```
````

Run on the prototype (`drafts/doc_uniform_entries.txt`, 32 examples, all pass; revision 1 adds the list, `np.unravel_index` and numpy's bool conversion: review r1 F11). `UniformTuckerTensorTrain.entries`'
docstring keeps the one-entry example and the refusal of the tuple, with a pointer here (§4 (a)).
