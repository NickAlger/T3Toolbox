# K2: the texts (revision 1)

Implementer, 2026-12-01, against `6229d101`. The design is `K2_DESIGN_NOTE.md`; this file holds the texts it changes or
writes, as K1's `k1/prose_edits.md` did. For the new module the texts are the design.

**Revision 1** (`K2_DESIGN_RESPONSE_r1.md`): the names of §1 as ruled (`vectors`, `sample`, `y`, `full_weight`;
`shape` and `mode_sizes` explained once in the module docstring); array members required; `check_probe_data`'s
paragraph on `z`, `r`, `c`; the rule of errors stated for the layer; the apply and entries checkers say why they take
the ragged sample; `affine_jet`'s mixed-form refusal a `TypeError` (§2.2 (e)). The draft's doctests pass again on the
rebuilt prototype.

**Revision 2** (`K2_DESIGN_RESPONSE_r2.md`; written by the builder): a number is a 0-d array wherever the member
test stands (R2-1); `affine_jet` refuses a mode that is neither an array nor a number with a `TypeError` (R2-2, §2.2
(f)); the builder's points as ruled (`K2_BUILD_NOTES.md` §7): one private form reader, each caller's own message (B1);
no mode a `ValueError` in the checkers (B2); the messages and `Raises` lists of B3 to B5; two private `typ.Any`s
tightened (B7); `affine_jet`'s numpydoc type lines (B8, §2.2 (b)); the second reviewer's preparation, F1 to F5:
`pack_if_ragged`'s relative role (§2.6), the data checkers reading their sample as its checker does, `pack_index`'s
own message for an uneven nested list, the member test exactly numeric (`np.number`, `np.bool_`), unpacking no mode
refused. The draft's doctests pass on the rebuilt prototype.

**Status.** §1 in full (the new module: every docstring, every signature, the module docstring; the examples were run
on a prototype and their outputs pasted from that run: `python -m doctest packing_draft.py` passes on the scratch
prototype, which is `6229d101` plus `k2/proto_edit.py`). §2 in full (every existing text K2 edits, before and after).
§3 the texts that depend on open points (written for my recommendations; marked).

## 1. `t3toolbox/backend/packing.py` (new)

The whole module, texts and code, is `k2/packing_draft.py` (838 lines; the private rule core `_check_against_z` at its
end is jets' function moved verbatim, its docstring replaced by §2.4 below). It is the text the build pastes; the
reviewer reads it there rather than here, so that there is one copy. Its signatures, verbatim
(`k2/signatures_draft.txt`):

```python
def form_of(
        value:  typ.Union[typ.Sequence[NDArray], NDArray],   # a per-mode object
) -> typ.Literal['ragged', 'packed']:                        # anything else raises a TypeError

def pack_vectors(
        vectors:  typ.Sequence[NDArray],           # len=d, elm_shape=F_in_i+lead+(Ni,); lead agrees across the modes
        N:        typ.Optional[int] = None,        # the packed width, static; None = max(Ni)
        len_P:    int = 0,                         # the number of leading jet axes (their sizes may differ by mode)
) -> NDArray:                                      # (d,)+F_in+lead+(N,): jet axes zero-filled, the edge zero-padded

def unpack_vectors(
        packed:      NDArray,                      # (d,)+lead+(N,)
        mode_sizes:  typ.Sequence[int],            # (N_0, ..., N_(d-1)), each 0 <= N_i <= N
) -> typ.Tuple[NDArray, ...]:                      # len=d, elm_shape=lead+(Ni,); on numpy views of packed

def pack_index(
        index:  typ.Sequence[NDArray],             # index^d: len=d, elm_shape=W, int; a member may be an int or a list
) -> NDArray:                                      # index^d: shape=(d,)+W, int

def unpack_index(
        index:  NDArray,                           # index^d: shape=(d,)+W, int
) -> typ.Tuple[NDArray, ...]:                      # index^d: len=d, elm_shape=W, int; on numpy views of index

def check_vectors(
        vectors:  typ.Sequence[NDArray],      # input jets: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,)
        order:    typ.Tuple[int, ...],        # the jet shape (n_1, ..., n_m): m = len(order) leading jet axes
        shape:    typ.Sequence[int],          # the mode sizes (N_0, ..., N_(d-1))
) -> None:

def check_index(
        index:  typ.Sequence[NDArray],        # index^d: len=d, elm_shape=W, int; a member may be an int or a list
        shape:  typ.Sequence[int],            # the mode sizes (N_0, ..., N_(d-1))
) -> None:

def check_probe_data(
        y:            typ.Sequence[NDArray],      # Y*: len=d, elm_shape=F+W+C+(Ni,); each C axis C's size or 1
        sample:       typ.Sequence[NDArray],      # input jets: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,), good
        order:        typ.Tuple[int, ...],        # the jet shape; F = tuple(n+1 for n in order)
        stack_shape:  typ.Tuple[int, ...] = (),   # C, the model's stack of base points; () unstacked
) -> None:

def check_apply_data(
        y:            typ.Union[NDArray, numbers.Number],   # Y*: shape=F+W+C or a number; each C axis C's size or 1

        sample:       typ.Sequence[NDArray],      # input jets: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,), good
        order:        typ.Tuple[int, ...],        # the jet shape; F = tuple(n+1 for n in order)
        stack_shape:  typ.Tuple[int, ...] = (),   # C, the model's stack of base points; () unstacked
) -> None:

def check_entries_data(
        y:            typ.Union[NDArray, numbers.Number],   # Y*: shape=W+C or a number; each C axis C's size or 1

        index:        typ.Sequence[NDArray],      # index^d: len=d, elm_shape=W, int, good
        stack_shape:  typ.Tuple[int, ...] = (),   # C, the model's stack of base points; () unstacked
) -> None:

def check_probe_full_weight(
        full_weight:  typ.Sequence[NDArray],      # len=d, elm_shape=F+W+C+(Ni,); each W and C axis its size or 1
        sample:       typ.Sequence[NDArray],      # input jets: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,), good
        order:        typ.Tuple[int, ...],        # the jet shape; F = tuple(n+1 for n in order)
        stack_shape:  typ.Tuple[int, ...] = (),   # C, the model's stack of base points; () unstacked
) -> None:

def check_apply_full_weight(
        full_weight:  typ.Union[NDArray, numbers.Number],   # shape=F+W+C or a number; each W and C axis its size or 1

        sample:       typ.Sequence[NDArray],      # input jets: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,), good
        order:        typ.Tuple[int, ...],        # the jet shape; F = tuple(n+1 for n in order)
        stack_shape:  typ.Tuple[int, ...] = (),   # C, the model's stack of base points; () unstacked
) -> None:

def check_entries_full_weight(
        full_weight:  typ.Union[NDArray, numbers.Number],   # shape=W+C or a number; each W and C axis its size or 1

        index:        typ.Sequence[NDArray],      # index^d: len=d, elm_shape=W, int, good
        stack_shape:  typ.Tuple[int, ...] = (),   # C, the model's stack of base points; () unstacked
) -> None:
```

What the module docstring says (in the draft, in full): the per-mode objects and their two forms; "the container is
the form"; only the edge is padded, the jets zero-filled; **what packing does not keep** (the widths; the per-mode jet
sizes); **the workflow, check, pack, sample** (the checkers on the ragged form against plain arguments, `frame_shape`
and `frame_stack_shape` for a user holding a frame, pack once, unpack an output with the mode sizes; what the engine
checks on the packed form and what only these checkers can); **what the packers guarantee** (a new array, numpy or
jax by the inputs, zero padding exactly; unpackers return views on numpy); the rule of the data and the full weight;
**the errors** (`TypeError` for a container, `ValueError` for a count, shape, size or dtype; checkers, not guarantees;
they run under `jit`). Its example runs the workflow end to end (`check_vectors`, `check_probe_data`, `pack_vectors`,
`ut3_sampling.ut3_probe` on the packed sample, `unpack_vectors`, against `x.probe`), then shows the checker refusing
packed data (the widths are gone).

## 2. The existing texts K2 edits

### 2.1 `backend/common.py`: `RaggedOrPacked`, and the three joiners

Before (`common.py:75-77`):

```python
NDArray = np.ndarray
if jax_available:
    NDArray = typ.Union[np.ndarray, jnp.ndarray]
```

After:

```python
NDArray = np.ndarray
if jax_available:
    NDArray = typ.Union[np.ndarray, jnp.ndarray]

RaggedOrPacked = typ.TypeVar('RaggedOrPacked', typ.Tuple[NDArray, ...], NDArray)
'''A per-site object in either of its two forms, ragged or packed, the same form in and out.

Ragged is a tuple of ``d`` arrays (a list is accepted where a tuple is, and a tuple is returned); packed is one array
with the site axis leading (a supercore, or packed vectors). A function annotated with it in several places takes
them all in one form and returns that form; mixed forms are a structural error. The two words are the ones
:py:func:`~t3toolbox.backend.packing.form_of` returns.'''
```

(A docstring literal, which the API page renders under "Attributes"; its first line has no colon, since napoleon
reads a colon there as `Type : description` (the note's §5.3). The name is
added to `__all__` after `'NDArray'`, so that `from t3toolbox.backend.common import *` gives it.)

`xcat` before (`common.py:362-384`, the header and the sequence branch):

```python
def xcat(
        x: typ.Union[NDArray, typ.Sequence],  # array (concat on axis 0) or sequence (concat as tuples); same kind as y
        y: typ.Union[NDArray, typ.Sequence],  # same kind as x
) -> typ.Union[NDArray, typ.Tuple]:           # x and y concatenated
    """Concatenate arrays or sequences.
    """
    ...
    if len(x) == 0:
        return y
    elif len(y) == 0:
        return x
    else:
        return tuple(x) + tuple(y)
```

After:

```python
def xcat(
        x:  RaggedOrPacked,     # an array (joined on axis 0), or a tuple or a list (joined as a tuple); y's form
        y:  RaggedOrPacked,     # x's form
) -> RaggedOrPacked:            # x and y joined: one array, or a tuple
    """Join two arrays on their first axis, or two sequences as one tuple (a list is taken as a tuple is). Mixed forms
    raise a ``TypeError``.
    """
    ...
    return tuple(x) + tuple(y)
```

`xappend` and `xprepend`: the headers only (their bodies return tuples already):

```python
def xappend(
        S:  RaggedOrPacked,     # an array, or a tuple or a list
        x:  NDArray,            # a slice of S (S an array) or an element (S a sequence)
) -> RaggedOrPacked:            # S with x appended: one array, or a tuple

def xprepend(
        x:  NDArray,            # a slice of S (S an array) or an element (S a sequence)
        S:  RaggedOrPacked,     # an array, or a tuple or a list
) -> RaggedOrPacked:            # S with x prepended: one array, or a tuple
```

### 2.2 `backend/jets.py`

**(a) The six texts that name `ut3_operations.unpack_vectors`** (decision 5): each names
`~t3toolbox.backend.packing.unpack_vectors` instead; the refusal messages say `packing.unpack_vectors(packed,
mode_sizes)`. The lines, before → after (only the name changes; no line is re-filled, each changed line stays
within 120 columns, checked):

- `:22` `:py:func:`~t3toolbox.backend.ut3_operations.unpack_vectors`, except in ...` → `:py:func:`~t3toolbox.backend.packing.unpack_vectors`, except in ...`
- `:417` `'ut3_operations.unpack_vectors(packed, mode_sizes)')` → `'packing.unpack_vectors(packed, mode_sizes)')`
- `:520` `'uniform layout) is refused: unpack it with ut3_operations.unpack_vectors(packed, '` → `'uniform layout) is refused: unpack it with packing.unpack_vectors(packed, '`
- `:581`, `:763`, `:1340` `:py:func:`~t3toolbox.backend.ut3_operations.unpack_vectors`` → `:py:func:`~t3toolbox.backend.packing.unpack_vectors``
- the doctest imports `:647`, `:996` `>>> from t3toolbox.backend.ut3_operations import pack_vectors` → `>>> from t3toolbox.backend.packing import pack_vectors`

**(b) `affine_jet`** (`jets.py:1487-1491`), the header:

```python
def affine_jet(
        ww:             RaggedOrPacked,             # V_i, len=d, elm_shape=W+(Ni,); or packed (d,)+W+(N,)
        *directions:    RaggedOrPacked,             # V_i, m of them, each of the form and shapes of ww
) -> RaggedOrPacked:                                # P_in_i⊗V_i, len=d, elm_shape=(2,)*m+W+(Ni,); or packed
                                                    #   (d,)+(2,)*m+W+(N,)
```

and the sentence of its docstring, before: "With no direction it returns ``ww`` as it is (``m = 0``: no jets)." After:
"With no direction it returns ``ww``'s arrays as they are (``m = 0``: no jets): a tuple of them, or the packed array
itself." The code: `return ww` → `return ww if is_ndarray(ww) else tuple(ww)`. The numpydoc `Parameters` and
`Returns` entries keep their descriptions; their three type lines say what the header says (B8, ruled):

```text
    ww: RaggedOrPacked
        The point. len=d, elm_shape=W+(Ni,); or packed, shape=(d,)+W+(N,)
    *directions: RaggedOrPacked
        The directions ``p_1 ... p_m``, each of the form and the shapes of ``ww``.
    ...
    RaggedOrPacked
        The input jet. len=d, elm_shape=(2,)*m+W+(Ni,); or packed, shape=(d,)+(2,)*m+W+(N,)
```

(before: `typ.Union[typ.Sequence[NDArray], NDArray]` on the first two, `typ.Union[typ.Tuple[NDArray, ...], NDArray]` on
the third).

**(c) `probe_data_metric`** (`jets.py:920-929`), the header:

```python
def probe_data_metric(
        order:            typ.Tuple[int, ...],              # the jet shape; F = tuple(n+1 for n in order)
        r:                RaggedOrPacked,                   # Y*: len=d, elm_shape=F+W+[K]+C+(Ni,); or packed
                                                            #   (d,)+F+W+[K]+C+(N,)
        block_weight:     typ.Optional[NDArray],            # shape=(d,)+F exactly; None = ones
        full_weight:      typ.Optional[RaggedOrPacked],     # in r's form and rank: the mode, F and the edge exact,
                                                            #   each other axis 1 or r's size; None = ones

        minibatch_scale:  typ.Optional[typ.Union[float, NDArray]],   # gamma: a number or a 0-d array; None = 1
) -> RaggedOrPacked:                                        # M r: Y, in r's form
```

(The comment column moves from 52 to 60 for the first group, as `Optional[RaggedOrPacked]` is longer than the old
`Optional[typ.Any]`; the two continuation lines move with it.)

**(d) The rule core moves** (decision 2, ruled): `_check_against_z` (`jets.py:1833-1898`) is deleted from
`jets` and `_check_of_type_of_z`'s one call becomes `packing._check_against_z(...)`. `jets` imports
`t3toolbox.backend.packing as packing`. No message changes (the body moves verbatim).

**(e) `affine_jet`'s mixed forms are a `TypeError`** (ruled; `jets.py:1563-1574`). Before:

```python
    if is_ndarray(ww):
        for j, p in enumerate(directions):
            if not is_ndarray(p) or tuple(p.shape) != tuple(ww.shape):
                raise ValueError('affine_jet: direction %d must be packed like ww, an array of shape %s; got %s'
                                 % (j, tuple(ww.shape), tuple(p.shape) if is_ndarray(p) else type(p).__name__))
        return _affine_jet_of_one_array(ww, directions, 1, xnp)
    d = len(ww)
    for j, p in enumerate(directions):
        if is_ndarray(p) or len(p) != d:
            raise ValueError('affine_jet: direction %d must be a sequence of %d arrays, as ww is' % (j, d))
```

After:

```python
    if is_ndarray(ww):
        for j, p in enumerate(directions):
            if not is_ndarray(p):
                raise TypeError('affine_jet: direction %d must be packed like ww, one array of shape %s; got a %s'
                                % (j, tuple(ww.shape), type(p).__name__))
            if tuple(p.shape) != tuple(ww.shape):
                raise ValueError('affine_jet: direction %d must be packed like ww, an array of shape %s; got %s'
                                 % (j, tuple(ww.shape), tuple(p.shape)))
        return _affine_jet_of_one_array(ww, directions, 1, xnp)
    d = len(ww)
    for j, p in enumerate(directions):
        if is_ndarray(p):
            raise TypeError('affine_jet: direction %d must be a sequence of %d arrays, as ww is; got one array'
                            % (j, d))
        if len(p) != d:
            raise ValueError('affine_jet: direction %d must be a sequence of %d arrays, as ww is' % (j, d))
```

Its numpydoc `Raises`, before: "ValueError / If a direction does not have the form of ``ww`` (a sequence of as many
arrays, or one array) or the shape of ``ww`` in some mode." After: "TypeError / If a direction is not in the form of
``ww`` (a sequence where ``ww`` is one array, or the reverse), or a mode of ``ww`` or of a direction is neither an
array nor a number (a number is a 0-d array). ValueError / If a direction has another number of arrays than ``ww``,
or another shape in some mode."

**(f) `affine_jet`'s modes** (R2-2; `jets.py:1575-1579`): a mode that is neither an array nor a number was an
`AttributeError` (`p_i.shape` of a list); it is a `TypeError` by the rule of the layer, and a number is read as a 0-d
array, as everywhere the member test stands. Before:

```python
        for i, (w_i, p_i) in enumerate(zip(ww, p)):
            if tuple(p_i.shape) != tuple(w_i.shape):
                raise ValueError('affine_jet: direction %d has the shape %s in mode %d, where ww has %s'
                                 % (j, tuple(p_i.shape), i, tuple(w_i.shape)))
    return tuple(_affine_jet_of_one_array(ww[i], [p[i] for p in directions], 0, xnp) for i in range(d))
```

After:

```python
        for i, (w_i, p_i) in enumerate(zip(ww, p)):
            for what, a in (('ww', w_i), ('direction %d' % j, p_i)):
                if not packing._is_member(a):
                    raise TypeError('affine_jet: mode %d of %s is one array (numpy or jax) or a number; got a %s'
                                    % (i, what, type(a).__name__))
            if tuple(np.shape(p_i)) != tuple(np.shape(w_i)):
                raise ValueError('affine_jet: direction %d has the shape %s in mode %d, where ww has %s'
                                 % (j, tuple(np.shape(p_i)), i, tuple(np.shape(w_i))))
    array = lambda a: a if is_ndarray(a) else np.asarray(a)                 # a number: a 0-d array
    return tuple(_affine_jet_of_one_array(array(ww[i]), [array(p[i]) for p in directions], 0, xnp) for i in range(d))
```

(The ragged modes are read only where a direction is given; with none, ``ww``'s arrays are returned as they are.)

### 2.3 `backend/fitting.py`

- `_check_data_space` (`:440-441`), before: "``value`` against ``z``'s shapes read off the frame, by the rule core of
  :py:mod:`~t3toolbox.backend.jets`: the axes of the stacks in ``size_one`` may be 1." After: "... by the rule core of
  :py:mod:`~t3toolbox.backend.packing`, the checkers' own: ...". The call `jets._check_against_z` →
  `packing._check_against_z`.
- `_y_metric_y_terms`' docstring `:372`: `(:py:func:`~t3toolbox.backend.jets._check_against_z`, against shapes read off
  the frame:` → `(:py:func:`~t3toolbox.backend.packing._check_against_z`, against shapes read off the frame:` (the
  line stays within 120).
- its header comment `:362`: `# the stack of base points (_stack_of_frame)` → `# the stack of base points
  (frame_stack_shape)`.
- `_stack_of_frame` (`:346-355`) is deleted; its one call (`:630`) becomes `sampling_variables.frame_stack_shape(frame)`.
  `fitting` imports `t3toolbox.backend.packing as packing`.

### 2.4 The moved core's docstring (`packing._check_against_z`), and its header's one change

The header is `jets`' but for `value`'s annotation (the maintainer's ruling on types, note §5.4): `typ.Any` becomes the
exact type, in a blank-line group of its own, the comment re-split (in the draft, as it stands):

```python
        kind:      str,                     # 'probe' | 'apply' | 'entries', for the messages

        value:     typ.Union[typ.Sequence[NDArray], NDArray, numbers.Number],   # y or the full weight: probe len=d,
                                                                                #   or one array; else one array

        expected:  ...
```

The body is byte for byte `jets`'.

Before (`jets.py:1845-1862`), its first paragraph: "The rule of a data-space object, ``y`` or the full weight, against
``z``'s shape: its one statement for the checkers (:py:func:`check_data`, through :py:func:`_check_of_type_of_z`, and
the batch's ``check``) and for the oracle's own sums of the data, which read ``y`` and the full weight without the
engine." and its last sentences: "The caller reads the shapes, off the sample (:py:func:`_check_of_type_of_z`) or off
the frame (the oracle). A ``ValueError`` naming the mode and the shapes. The engine states the same rule for itself,
in its own words, in ``sampling_variables._check_y`` and ``_check_full_weight``."

After, the first paragraph: "The rule of a data-space object, ``y`` or the full weight, against ``z``'s shape: its one
statement for the checkers of this module (``check_*_data``, ``check_*_full_weight``), for the old checkers of
:py:mod:`~t3toolbox.backend.jets` and the batch's ``check`` that use it, and for the oracle's own sums of the data,
which read ``y`` and the full weight without the engine." The last sentences: "The caller reads the shapes: off a
ragged sample (this module's checkers; ``jets._check_of_type_of_z``) or off the frame (the oracle). A ``ValueError``
naming the mode and the shapes. The engine states the same rule for itself, in its own words, in
``sampling_variables._check_y`` and ``_check_full_weight``." The paragraphs between (the rule, how ``expected`` is
read) are unchanged.

### 2.5 `backend/sampling_variables.py`: `frame_stack_shape` (new, after `frame_shape`; in `__all__` after it)

```python
def frame_stack_shape(
        frame:  typ.Tuple,                  # any of the four forms (frame_form)
) -> typ.Tuple[int, ...]:                   # C, the stack of base points
    '''The stack of base points ``C`` of a frame or a corewise point, for any of its four forms (:py:func:`frame_form`):
    the leading axes of the first Tucker core (``D[0]``, or ``B[0]`` of a point) on the ragged layout, the axes after
    the mode axis of the Tucker supercore on the uniform one; Python ints. It raises as :py:func:`frame_form` does.
    With :py:func:`frame_shape` it is what the data checkers of :py:mod:`~t3toolbox.backend.packing` need from a
    frame. The data and the full weight cannot give ``C``: shared by the stack, their ``C`` axes may be 1.

    >>> import numpy as np
    >>> from t3toolbox.backend.sampling_variables import frame_stack_shape
    >>> B = (np.ones((5, 2, 4)), np.ones((5, 2, 5)))                # C = (5,)
    >>> G = (np.ones((5, 1, 2, 2)), np.ones((5, 2, 2, 1)))
    >>> frame_stack_shape((B, G)), frame_stack_shape((B, G, G, G))
    ((5,), (5,))
    >>> Bsc, Gsc = np.ones((2, 5, 2, 6)), np.ones((2, 5, 2, 2, 2))  # supercores: d leads, then C
    >>> frame_stack_shape((Bsc, Gsc, (4, 5), None))
    (5,)
    '''
```

(The outputs are from a run of this example on the prototype.)

### 2.6 `backend/ut3_operations.py`

The module docstring, before (`:7-9`): "``ut3_squash_tails``/``ut3_reverse``, stack/unstack + leaf structure, and the
packing seam (``pack_vectors``/``unpack_vectors``/``is_packed``/``pack_if_ragged``) behind the packedness-mirror
convention (user-facing ops mirror the input's packedness)." After: "``ut3_squash_tails``/``ut3_reverse``,
stack/unstack + leaf structure, and the packing seam (``is_packed``/``pack_if_ragged``) behind the packedness-mirror
convention (user-facing ops mirror the input's packedness). ``pack_vectors`` and ``unpack_vectors`` are
:py:mod:`~t3toolbox.backend.packing`'s, re-exported here." The two definitions (`:128-188`) are replaced by one
import line, `from t3toolbox.backend.packing import pack_vectors, unpack_vectors     # re-exported (__all__)`; the
`__all__` entries stay.

`pack_if_ragged`'s docstring (`:206-207`, F1 of the second reviewer's preparation): its relative role
`` :py:func:`pack_vectors` `` resolves today and to nothing after the move (autoapi documents no re-export, and `-W`
does not warn). Before: "``len_P`` as in\n    :py:func:`pack_vectors`." After: "``len_P`` as in\n
:py:func:`~t3toolbox.backend.packing.pack_vectors`." (the second line, 4 + 53 columns).

### 2.7 `backend/uniform_fitting.py`

Two references to the packer's home: `:68` `:py:func:`~t3toolbox.backend.ut3_operations.pack_vectors`` →
`:py:func:`~t3toolbox.backend.packing.pack_vectors``; `:7` "(with :py:func:`pack_sample` and ``pack_vectors``)" →
"(with :py:func:`pack_sample` and :py:func:`~t3toolbox.backend.packing.pack_vectors`)". Nothing else.

## 3. The open point, closed

O6 (the union alias): **none** (the maintainer, `K_ARC_DECISIONS.md` 92: "spell out the exact type in the function
signature"). No text depends on it any longer: `form_of` writes `typ.Union[typ.Sequence[NDArray], NDArray]` out; the
moved core's `value` and `_check_data`'s write their exact type, `typ.Union[typ.Sequence[NDArray], NDArray,
numbers.Number]` (§2.4's header note); the batch's and the engine's signatures are their next slices'.
