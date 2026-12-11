# K7's texts: the refusals, the library texts, the page section, the test infrastructure's docstrings

Written by the K7 implementer (plan phase, 2026-12-05), on `graded-messages` at `126b2b90` (the library is K6's
`e2dbba9b`); **revision 1** by the second K7 implementer (2026-12-05, after review round 1 and decision 176), on
`53967d24` (the same library). Every library text here was run on a scratch copy of `git archive HEAD` (never the
working tree): **`k7/proto_lib.py TREE` applies every library text of §1 that is code**
(revision 2; parts `G1`, `F14`, `F5`, `F6`,
`S4`, `G3`; each edit asserted to apply once), and `k7/helpers_hostile.py TREE` applies design B's helper edits.
The refusal rows were run by `k7/carried_today.py` (rev 0), `k7/members_today.py`,
`k7/store_refusals.py`, `k7/g1_check.py` (rev 1; records in `k7/records/`, `_base` for today, `_lib` for the
prototype). The test-infrastructure modules are the prototypes `k7/proto/test_junk_coverage.py` and
`k7/proto/_hostile.py` (design drafts: where the builder or a reviewer finds better, the note's decisions say what must
hold). **Revision 1 is the lean design** (the maintainer
answered O1 against the plugin; the lean design is the note's main option, his final word pending): §2 and §3 are its
texts; the plugin's drafts are kept, withdrawn, in `k7/proto/plugin_withdrawn/`.

Sections: §0 every refusal K7 adds or changes; §1 every library text K7 writes or changes, in full; §2 the page
sections (`docs/contributor/testing_strategy.md`), in full; §3 the docstrings of the test infrastructure; §4 the
annotations; §5 what is not written here.

Notation as in K5's and K6's prose: `<given>` is `packing._given`'s words (`one array (packed)`, `a tuple (ragged)`,
`a list (ragged)`, `a NoneType`, ...). Every row's named fix is run to its end by its test (note §5).

---

## 0. Every refusal K7 adds or changes

### The stores of a frame or a point, by their container (carried from K5: decisions 154 to 156; ruled O2, decision 176)

`sampling_variables.frame_form` reads the layout off the first store (today, `:1867`) and nothing else of the others;
from K7 it also reads each other store's container, so that every reader of a frame refuses a mixed frame in the
library's words before any shape is read. **Who reaches `frame_form`** (a trace of every caller in five test files,
`k7/frame_form_trace.py`, record `records/frame_form_trace_base.txt`, the same set as the reviewer's trace): the engine
(`_closure_facts`), every twin and ragged sampling function (`_require_layout`), the public readers
**`frame_shape`, `frame_stack_shape`, `frame_padded_width`**, the oracle (`LeastSquaresOracle.query`,
`_y_metric_y_terms`), the geometries (`_require_frame_form`: each geometry's `base_point` and `point_tangent`), and the
frontend's `fitting._frontend_frame` (the frontend `LocalModel.frame`). Each refuses a mixed frame with the rows below
(`k7/store_refusals.py`, records `records/store_refusals_base.txt`, `_lib.txt`).

| row | where | condition | exception | words | fix run |
|---|---|---|---|---|---|
| F1 | `frame_form`, so: the engine; every twin; `frame_shape`, `frame_stack_shape`, `frame_padded_width`; the oracle's `query`; the uniform geometries' `base_point` and `point_tangent`; the frontend `LocalModel.frame` | a uniform frame (`frame[0]` one array, six elements) one of whose stores `U`, `L`, `R` is not one array | `TypeError` (today: a list of padded slices of one shape **runs** in every reader but the frontend's, which raises `AttributeError: 'list' object has no attribute 'shape'`; ragged cores: numpy's `ValueError` "inhomogeneous shape" in the engine, a twin and the oracle, `IndexError` on numpy 1.22, and the three readers **run**) | `sampling_variables: a uniform frame's stores are supercores, one array each (its layout is read off the first, D); got <S> as <given>; stack padded slices with np.stack(<S>), and convert a ragged frame whole with ufv_conversions.t3frame_to_ut3frame` | `np.stack` of the padded slices: bitwise the supercore's call (measured: `True`); the ragged frame converted whole: the ragged call per element |
| F2 | the same | a uniform point (`frame[0]` one array, four elements) whose `G` is not one array | `TypeError` (today as F1) | `sampling_variables: a uniform point's cores are supercores, one array each (its layout is read off the first, B); got G as <given>; stack padded slices with np.stack(G), and convert a ragged point whole with ut3_conversions.t3_to_ut3` | as F1 (measured: `True`) |
| F3 | the same | a ragged frame (`frame[0]` a tuple or a list, four elements) one of whose stores `U`, `L`, `R` is one array | `TypeError` (today: an array of `d` cores of one shape **runs**, read as `d` cores; a padded supercore **runs** in the engine, `frame_shape`, `frame_stack_shape` and the oracle where nothing reads the store, `'z'` reads `D` and `L` only; `frame_padded_width` gives its own `TypeError` "a ragged frame or point has no padded width"; the frontend `ValueError: Inconsistent T3Frame.`) | `sampling_variables: a ragged frame's stores are tuples or lists of d cores (its layout is read off the first, D); got <S> as <given>; for d cores of one shape pass tuple(<S>), and convert a uniform frame whole with ufv_conversions.ut3frame_to_t3frame` | `tuple(U)`: bitwise today's call; the uniform frame converted whole: its ragged twin |
| F4 | the same | a ragged point (two elements) whose `G` is one array | `TypeError` (today: numpy's `einsum` `ValueError` in the engine and the oracle, or a run for `d` cores of one shape; `frame_shape` and `frame_stack_shape` **run**) | `sampling_variables: a ragged point's cores are tuples or lists of d cores (its layout is read off the first, B); got G as <given>; for d cores of one shape pass tuple(G), and convert a uniform point whole with ut3_conversions.ut3_to_t3` | as F3 |

`<S>` is the store's name: `U`, `L`, `R` on a frame (the engine's names; `D` is the first, never refused here), `G` on
a point (the frontend's names `B`, `G`; the engine's `D`, `L`). A `PackedVectors` as a store gets `<given>` `a
PackedVectors` (no store is ever one). **A jax array, and a tracer, as a store read as one array** (`is_ndarray`
includes `jnp.ndarray`, which a tracer is): measured, `frame_form` of a frame of jax stores is `('uniform',
'manifold')`, and the engine under `jax.jit` with the four stores traced runs (`records/store_refusals_lib.txt`, last
lines). Unchanged: a frame that is not a tuple or a list, or of a count that no layout has, keeps today's `ValueError`
(`frame_form`'s two rows; note D9).

**The test that pins today's behaviour changes knowingly** (`tests/test_ragged_sequences.py`,
`TestTheUniformBackend.test_a_store_given_as_a_sequence_of_cores`, written by K5 for this hand-over): it becomes the
four rows above, each with its whole message and its fix run, through the engine, one twin of each module, the
oracle, **and one row through a public reader (`frame_stack_shape`)**; its docstring's "not yet refused" sentence goes.

### The held variables (`sampling_variables._check_form`): row E7's second ending (carried from K5: decision 157)

| row | condition | exception | words (was) |
|---|---|---|---|
| E7 | a `PackedVectors` held where one array with no mode axis is due (`f`, `r_block_sumsq`, `Jp_norm_sq` of any kind; apply's and entries' `z`, `r`, `w_tilde`, `Jp`) | `TypeError` (unchanged) | `sampling_variables: the held <name> is one array of shape <expected>; got a PackedVectors (the held <name> has no mode axis; a PackedVectors holds a per-mode object)` (was `... (an apply or entries c has no mode axis: its .array is not one either)`, which told a probe kind's held `f` about "an apply or entries c") |

The first ending (`its .array is the packed array`, for a variable with a mode axis) is unchanged. Fix run: one array
of `<expected>` (for a transpose's `c`, the array itself): the call runs.

### The directions on a uniform frame (`sampling_variables._require_uniform_engine_arguments`): rows E8 and E9's fixes (carried from K5: decision 157)

Today's fixes name the converters without the widths; on a frame padded wider than its default widths
(`from_t3(x, N=7, n=4, r=4)`) the named fix meets row E12 next (measured: `k7/carried_today.py`, "E9 fix as named":
`ValueError: ... D_dot has shape (3, 3, 5), where ... the stores give the core axes (4, 7)`). The fix names the
widths, read off the frame:

| row | condition | exception | words (was) |
|---|---|---|---|
| E8 | `variations` given and `V` or `H` not one supercore | `TypeError` (unchanged) | `sampling_variables: on a uniform frame the direction <name> is one supercore, (d,)+K+C+<core>; got <given>; a UT3Variations' .data[:2] is (V, H), and ufv_conversions.t3variations_to_ut3variations(variations, N=<N>, nD=<nD>, nU=<nU>, rL=<rL>, rR=<rR>) converts ragged variations at this frame's widths` (was `... ufv_conversions.t3variations_to_ut3variations converts ragged variations`) |
| E9 | `core_directions` given and `D_dot` or `L_dot` not one supercore | `TypeError` (unchanged) | `sampling_variables: on a uniform frame the direction <name> is one supercore, (d,)+K+C+<core>; got <given>; a uniform tensor's .data[:2] is (D_dot, L_dot), and ut3_conversions.t3_to_ut3(direction, N=<N>, n=<nD>, r=<rL>) converts a ragged one at this frame's widths` (was `... ut3_conversions.t3_to_ut3 converts a ragged one`) |

`<N>` the frame's padded width (`frame_padded_width`), `<nD>` `D`'s rank axis (`frame[0].shape[-2]`), `<nU>` `U`'s
middle axis, `<rL>` `L`'s first bond axis (`frame[2].shape[-3]` on a frame, `frame[1].shape[-3]` on a point), `<rR>`
`R`'s. Fix run, on a point padded wider (`N=7, n=4, r=4`) and on a frame padded unequally (`rL=3, rR=5`): the
direction converted with the named widths gives the ragged call's values per element (measured for E9 on the point:
`carried_today.py`, "E9 fix with the widths, equal to ragged": `True`). On a point `t3_to_ut3`'s `squash_tails=True`
is the default and is right: a ragged direction at a point of boundary ranks 1 has boundary ranks 1.

### The rescalings, frontend and backend: a sample member that is not an array (carried from K6: decision 168; ruled O4 and m5, decision 176)

One private reader, `jets._require_sample_members(sample, name)` (prose §1.6), called after the container's check
(`_require_ragged`) by the two frontend rescalings (through `fitting._sample_widths`, whose own 0-d check it replaces)
and by the four backend faces that read a ragged sample's members. Its rule is the layer's (`packing._is_member`):
an array (numpy or jax, a tracer included), else a `TypeError`; a number is an array of shape `()`, with no mode edge,
a `ValueError` (F3 of K6, the words unchanged).

| row | where | condition | exception | words | fix run |
|---|---|---|---|---|---|
| F5 | `fitting.probe_rescale_coordinates`, `fitting.apply_rescale_coordinates` | a member of the sample that is not an array or a number (`None`, a string, a list, a tuple, a dict) | `TypeError` (today: `None`, a string, a dict the shape's `ValueError` "has shape ()"; a list or a tuple **runs**, converted to an array by the arithmetic) | `<f>: sample (mode <i>) is one array (numpy or jax) of shape F_in_i+W+(N_i,); got a <type>` | the member as an array (`np.asarray`): the result equals the backend's on the same arrays |
| F5b | `data_preparation.probe_rescale_coordinates`, `apply_rescale_coordinates`, `probe_rescale_direction`, `apply_rescale_direction` (backend; the two direction functions are also the frontend's, re-exported) | the same | `TypeError` (today: `None` **runs and returns an array of shape `(N_i,)` of `nan`** for that mode in the two coordinate functions (m5), numpy's `TypeError` in the direction functions; a string numpy's `ValueError` or `UFuncTypeError`; a dict numpy's `TypeError`; a list or a tuple **runs**) | as F5, `<f>` the backend function's name | as F5 |
| F5c | the same four backend faces | a member that is a number | `ValueError` (today: **runs, and returns an array of the scales' shape `(N_i,)`** for that mode: measured, `[(6, 4), (5,), (6, 3)]`) | `<f>: sample (mode <i>) has shape (); an input jet has at least one axis, its mode edge last` (K6's F3 words, now on the backend faces too) | an array of the member's mode shape |

Records: `records/members_base.txt` (today) and `records/members_lib.txt` (the prototype), every member kind through
fourteen readers of a sample.

**A list member is legal nowhere on the sampling path today**, so F5 refuses nothing a sampling call accepts: the same
sample is refused by the frontend's sampling methods and the checkers (`TypeError`, "vectors[1] must be one array
(numpy or jax) of shape W+(Ni,); got a list"), and on the backend the engine, its twins and the oracle **crash** on it
(`AttributeError: 'tuple' object has no attribute 'ndim'`, deep in `contractions.jet_contract`: G-4, note §6). It
runs today only in the six rescaling functions above, which turn it into an array by their arithmetic. A new refusal
of what runs there: for the orchestrator (decision 176 asked to be told before it is refused; the note's O4).

### The ragged sample: a member that is not an array (G-4; ruled, decisions 179 and 180)

| row | where | condition | exception | words | fix run |
|---|---|---|---|---|---|
| F6 | `sampling_variables._require_ragged_engine_sample`, so: the engine, every ragged sampling function (`t3_probe`, `t3_apply`, `tv_probe`, ...), the oracle on a ragged batch, **whatever it is asked, its own sums (`y_block_sumsq`) included** | a member of a ragged sample (probe, apply) that is not an array or a number | `TypeError` (today: a list or a tuple **crashes**, `AttributeError` in `contractions.jet_contract`; `None`, a string, a dict the shape's `ValueError` "every input must have the sample stack W ... w[1] has shape ()"; and the oracle's sums-only query **runs** on all five, `records/members_r2_base.txt`) | `sampling_variables: every input is one array (numpy or jax); w[<i>] is a <type>` | the member as an array: the call runs, equal to the call on arrays |

A number member keeps the shape's `ValueError`. The uniform layout's sample is one array, refused on entry already.

### Rows whose named fix was "its `.array`" (K6's C3, C4, C8; S4 of review r1, ruled in decision 176)

`probe_data_metric` and `affine_jet` hold no masks; "its `.array`" of a `PackedVectors` whose padding holds junk
hands them input outside their precondition. Where the function takes the ragged form, the words name `.unpack()`
only; where only a packed array will do (the full weight of a packed `r`), they state the precondition.

| row | where | condition | exception | words (was) |
|---|---|---|---|---|
| C3 | `jets._probe_pair` (`probe_data_metric`'s `r`) | `r` a `PackedVectors` | `TypeError` (unchanged) | `probe_data_metric: r is a tuple or a list of d arrays (ragged) or one packed array; got a PackedVectors (its .unpack() is the ragged form)` (was `... (its .unpack() is the ragged form, its .array the packed one)`) |
| C4c | `jets._probe_pair`, packed `r` | the full weight a `PackedVectors` | `TypeError` (unchanged) | `probe_data_metric: the full weight is in the form of r, one packed array; got a PackedVectors (its .array is the packed array, whose padding must be finite: this function holds no masks)` (was `... (its .array is the packed array)`) |
| C8 | `jets.affine_jet` | `ww` or a direction a `PackedVectors` | `TypeError` (unchanged) | `affine_jet: <ww or direction j> is a tuple or a list of d arrays (ragged) or one packed array; got a PackedVectors (its .unpack() is the ragged form)` (was `... (its .unpack() is the ragged form, its .array the packed one)`) |

**The fixes, run on a hostile object** (a `PackedVectors` with `inf`, `-inf`, `nan` in its padding; the test's rows):
C3 and C8: `.unpack()`, then the call, against the call on the ragged data: equal values (the ragged form has no
padding). C4c: `.array` with **finite** junk in the weight's padding and zero padding in `r`: the result's padding is
zero and its real slots equal the ragged call's; with `inf` in the weight's padding the real slots still equal and the
padding is not finite, which is what the words warn of (asserted, so that the words cannot drift from the function).
Kept as it is, checked: the backend batch's `_W` refusal (`backend/fitting.py:306`) names `.array` too, but a batch's
sample goes only to the oracle, which selects it: its words are true of any padding. The engine's, the oracle's and
`ut3_unscale_coordinates`' `.array` endings (`packing._packed_refusal_end`) are mask-holders': true of any padding.

---

## 1. Every library text K7 writes or changes, in full

### 1.1 `backend/sampling_variables.py::frame_form` (F1 to F4): the docstring's paragraph and the code after the count

The docstring, after "Anything else raises a ``ValueError``." (`:1855`), one paragraph added:

```
    **Then each store's container**, the first excepted (it gave the layout): on the uniform layout every other store
    is one array (a list or a tuple of padded slices, or of ragged cores, is a ``TypeError`` naming ``np.stack`` and
    the converter of a whole ragged frame or point); on the ragged layout a tuple or a list (one array is a
    ``TypeError`` naming ``tuple(...)`` and the converter of a whole uniform frame or point). Every reader of a frame
    calls this first, so a mixed frame is refused before any shape is read.
```

The code, after the count check (`:1873`), in place of the return (as run: `k7/proto_lib.py`, part `F14`):

```python
    manifold = counts[uniform, len(frame)] == 'manifold'
    names = ('D', 'U', 'L', 'R') if manifold else ('B', 'G')
    for name, store in zip(names[1:], frame[1:len(names)]):     # the first store gave the layout: each other one's form
        if uniform and not is_ndarray(store):
            raise TypeError("sampling_variables: a uniform %s are supercores, one array each (its layout is read off "
                            "the first, %s); got %s as %s; stack padded slices with np.stack(%s), and convert a "
                            "ragged %s whole with %s"
                            % ("frame's stores" if manifold else "point's cores", names[0], name,
                               packing._given(store), name, 'frame' if manifold else 'point',
                               'ufv_conversions.t3frame_to_ut3frame' if manifold else 'ut3_conversions.t3_to_ut3'))
        if not uniform and not isinstance(store, (tuple, list)):
            raise TypeError("sampling_variables: a ragged %s are tuples or lists of d cores (its layout is read off "
                            "the first, %s); got %s as %s; for d cores of one shape pass tuple(%s), and convert a "
                            "uniform %s whole with %s"
                            % ("frame's stores" if manifold else "point's cores", names[0], name,
                               packing._given(store), name, 'frame' if manifold else 'point',
                               'ufv_conversions.ut3frame_to_t3frame' if manifold else 'ut3_conversions.ut3_to_t3'))
    return ('uniform' if uniform else 'ragged'), counts[uniform, len(frame)]
```

(The words are the table's; the builder may write the two messages as two literal strings per layout if that reads
better: the table is the contract.) The engine's `Raises` paragraph (`:2127-2131`) gains, at the end of the
`TypeError` item: "``, or a store of the frame is in the other layout's form than its first (one array among the
ragged layout's tuples, a tuple or a list among the uniform layout's supercores)``".

### 1.2 `backend/sampling_variables.py::_check_form` (E7): the one line

```python
                            % (where, expected, 'its .array is the packed array' if per is not None else
                               'the held %s has no mode axis; a PackedVectors holds a per-mode object' % where))
```

### 1.3 `backend/sampling_variables.py::_require_uniform_engine_arguments` (E8, E9): the fixes with the widths

The two `fix` strings of the loop over the directions (`:1968-1971`) become (the widths read before the loop):

```python
    manifold = len(frame) == 6
    widths = dict(N=N, nD=np.shape(frame[0])[-2], nU=np.shape(frame[1 if manifold else 0])[-2],
                  rL=np.shape(frame[2 if manifold else 1])[-3], rR=np.shape(frame[3 if manifold else 1])[-3])
    for names, given, fix in ((('V', 'H'), variations, "a UT3Variations' .data[:2] is (V, H), and "
                               'ufv_conversions.t3variations_to_ut3variations(variations, N=%(N)d, nD=%(nD)d, '
                               'nU=%(nU)d, rL=%(rL)d, rR=%(rR)d) converts ragged variations at this frame\'s widths'
                               % widths),
                              (('D_dot', 'L_dot'), core_directions, "a uniform tensor's .data[:2] is (D_dot, L_dot), "
                               'and ut3_conversions.t3_to_ut3(direction, N=%(N)d, n=%(nD)d, r=%(rL)d) converts a '
                               "ragged one at this frame's widths" % widths)):
```

(Its docstring's "or the converters for a direction" becomes "or the converters for a direction, with the frame's
widths".)

### 1.4 `fitting.py::_require_at_frame` (G-1, a bug found by revision 0's hostile measurement: note §6, m2)

Today it compares a uniform frame's supercores **unmasked** (`frame.data[:4]`), against `safety.frames_equal`'s stated
contract ("callers pass real content only -- a padded representation masks its supercores first") and against the
two siblings it says it mirrors (`UT3Tangent._check_same_tangent_space` and `stack_tangents`,
`uniform_manifold.py:246-266`, `:816-822`), so a trial tangent at a frame equal to the model's on its real slots and
different in its padding is refused in safe mode as "at a different frame". **Released in this form since 2026.2.0**
(`git show v2026.2.0:t3toolbox/fitting.py`, and `v2026.3.0` to `v2026.5.0`: the same line): a CHANGELOG "Fixed"
line for P19. The fix (m2) also compares the two frames' mode sizes and rank masks first, structurally, as the
sibling compares its variations' masks: without it, under `safety.unsafe()` or a trace (where the numerical compare
is skipped) a valid tangent at a frame of other rank masks is accepted (measured, `k7/g1_check.py`, records
`g1_check_r2_*.txt`: today's tree ACCEPTS it in unsafe mode and under `jax.jit`; the fix refuses it in safe mode,
unsafe mode and under `jit`). A difference of rank masks is structural, as the house philosophy has it: the masks are
the uniform layer's ranks, host numpy, valid under `jit`. The docstring's last sentence and the first line of the
body become (as run: `k7/proto_lib.py`, part `G1`):

```python
    ``T3Tangent``'s same-tangent-space guard. On the uniform layer, as in ``UT3Tangent``'s guard and
    ``stack_tangents``: the mode sizes and the rank masks compared first (structural, always: different masks are
    a different tangent space), then the four supercores masked (``ufv_masking.ufv_apply_frame_masks``), since the
    tangent space depends only on the real slots and frames equal up to don't-care padding are the same frame.'''
    if _is_uniform_frame(frame) and isinstance(p.frame, ubv.UT3Frame):
        if p.frame is not frame and (tuple(p.frame.shape) != tuple(frame.shape) or p.frame.masks != frame.masks):
            raise ValueError("trial tangent must live at the model's frame: its frame has %s, a different tangent "
                             'space' % ('other mode sizes (%s vs %s)' % (tuple(p.frame.shape), tuple(frame.shape))
                                        if tuple(p.frame.shape) != tuple(frame.shape) else 'other rank masks'))
        a, b = ufv_masking.ufv_apply_frame_masks(frame.data), ufv_masking.ufv_apply_frame_masks(p.frame.data)
    else:
        a, b = (frame.data[:4], p.frame.data[:4]) if _is_uniform_frame(frame) else (frame.data, p.frame.data)
```

with `import t3toolbox.backend.ufv_masking as ufv_masking` after the module's `ufv_conversions` import. The structural
shape compare and the numerical compare below it are unchanged (they read the masked supercores, whose shapes are the
supercores'). A tangent whose frame is not a `UT3Frame` on a uniform model keeps today's path (the shape compare).
`UT3FrameMasks` compares by value (`common.ValueHashedMasks`), on host numpy: valid under `jit`.

### 1.5 The precondition of two raw functions, stated (G-3: the coverage test's prototype found them unstated)

The plan's §1.3 names `affine_jet` among the raw functions that state "zero padding in" as their precondition; its
docstring does not, and the backend batch's `data_metric` (which calls `probe_data_metric` on a packed batch) does not
either. `probe_data_metric`'s own sentence (`jets.py:952-953`) is the model.

`backend/jets.py::affine_jet`, after "It checks only what it needs to stack: each direction has the form and the shapes
of ``ww``." (`:1644-1645`):

```
    It holds no masks: on vectors packed for the uniform layout each padded slot of the result is the matching slot of
    the point or of a direction, so with zero padding in, the result's padding is zero (and junk in a padding stays in
    the padding: it reaches no real slot).
```

`backend/fitting.py::LeastSquaresBatch.data_metric`, after "...the block weight needs none)." (`:202-203`):

```
    It holds no masks: on a packed probe batch, with zero padding in ``r`` and finite padding in the full weight, the
    result's padding is zero (the frontend batch, which carries the mode sizes, selects the padding away).
```

### 1.6 `backend/jets.py::_require_sample_members` (new, private) and its six callers (F5, F5b, F5c; O4, m5)

Beside `_require_ragged` (as run: `k7/proto_lib.py`, part `F5`):

```python
def _require_sample_members(
        sample:  typ.Sequence[typ.Any],     # a ragged sample, its container already read (_require_ragged)
        name:    str,                       # the public function, for the messages
) -> None:
    '''Each member of a ragged sample by the layer's rule (``packing._is_member``): an array, else a ``TypeError``;
    a number is an array of shape (), with no mode edge to read, a ``ValueError``.'''
    for i, w_PWo in enumerate(sample):
        if not packing._is_member(w_PWo):
            raise TypeError('%s: sample (mode %d) is one array (numpy or jax) of shape F_in_i+W+(N_i,); got a %s'
                            % (name, i, type(w_PWo).__name__))
        if np.ndim(w_PWo) == 0:
            raise ValueError('%s: sample (mode %d) has shape (); an input jet has at least one axis, its mode edge last'
                             % (name, i))
```

Called: in `fitting._sample_widths` in place of its own loop (the frontend's two rescalings); in
`data_preparation.probe_rescale_direction`, `apply_rescale_direction`, `probe_rescale_coordinates`,
`apply_rescale_coordinates`, the line after `_require_ragged(sample, name, 'sample')` (imported beside
`_require_same_count`). Each function's `Raises` gains "a member of the sample that is not an array (a
``TypeError``), or a number (a ``ValueError``)" where it lists its structural refusals (`_sample_widths`'s docstring:
"each member by ``jets._require_sample_members``").

### 1.7 `backend/sampling_variables.py::_require_ragged_engine_sample` (F6; S2 of review r2)

After the entries index's count check, at the end of the function (as run: `k7/proto_lib.py`, part `F6`; not in
`_check_stacks`, which is removable pending O-18 and which the oracle's sums-only route does not call):

```python
    if kind != 'entries':                               # the input jets' members, by the layer's rule (F6)
        for i, w in enumerate(sample):
            if not packing._is_member(w):
                raise TypeError('sampling_variables: every input is one array (numpy or jax); w[%d] is a %s'
                                % (i, type(w).__name__))
```

Its docstring's "its members are read after" becomes "the input jets' members by ``packing._is_member`` (a
``TypeError``), the entries index's after (``_require_index_members``)". The engine's `Raises` (`TypeError` item)
gains "``, or a member of a ragged sample that is not an array``". The entries index is untouched (its members may be
lists, K3).

### 1.8 The two refusals that named a `PackedVectors`' `.array` (S4: C3, C4c, C8)

`backend/jets.py::_probe_pair` (`:424-425`) and `affine_jet` (`:1704-1705`): the end `'(its .unpack() is the ragged
form, its .array the packed one)'` becomes `'(its .unpack() is the ragged form)'`. `_probe_pair`'s packed branch
(`:451-453`): `'(its .array is the packed array)'` becomes `'(its .array is the packed array, whose padding must be
finite: this function holds no masks)'`, the `% (name, what)` on its own line. (As run: part `S4`.) These are
library messages: P19's upgrade note lists them as changed words (not refusals: the type is unchanged).

### 1.9 `corewise_equal`'s docstrings (m3, decision 176: no change of behaviour)

`PackedVectors.corewise_equal` (`uniform_tucker_tensor_train.py:294-301`), its first sentence:

```
        """Bitwise equality of the REPRESENTATIONS: the same mode sizes and equal stored arrays, the padding included,
        compared by numpy's rule for ``nan`` (a ``nan`` is unequal to itself, so an object with ``nan`` in its padding
        is not corewise-equal even to itself). A Python ``bool``, ...
```

`UniformTuckerTensorTrain.corewise_equal` (`:687-693`):

```
        """Bitwise equality of the REPRESENTATIONS: same ``shape``, bitwise-equal rank masks, and equal stored
        supercores, the padding included, compared by numpy's rule for ``nan`` (a ``nan`` is unequal to itself, so a
        tensor with ``nan`` in its padding is not corewise-equal even to itself). ``False`` on any mismatch, never
        raises. For tensor-level equality (padding and gauge don't matter) use :py:meth:`allclose`."""
```

Whether equality of uniform objects should read the real parts only is kept for the discussion after the arc
(decision 176). The tests that meet it under hostile padding compare the real slots (note §5).

### 1.10 Not changed (O3, ruled KNOWN): the corewise retraction and projection (G-2, m4)

Nothing in the library. The coverage test registers the rows as KNOWN (note §2, A), each with its reason, the fix named
("one selection of the result with the geometry's masks, host constants, in `UniformCorewiseGeometryOps.retract` /
`project` and `utv_operations.utv_corewise_retract`") and its owner (the backlog's audit of the uniform retractions,
`PACKING_PLAN.md` §10).

---

## 2. The page sections: `docs/contributor/testing_strategy.md` (the lean design; the maintainer's word pending)

### 2.1 The precision "Garbage means FINITE garbage" (`:77-81`) becomes

```
- **What garbage may be depends on who holds the masks.** The sampling layer (the engine and the functions built on
  it, the oracle's own sums, `ut3_unscale_coordinates`) selects every input's padding away, `where(mask, x, 0)`, so
  there `inf` and `nan` in a padded slot reach nothing. The rest of the uniform library masks by multiplication, so
  a NaN or inf in a padded slot survives as `0·NaN = NaN`: there the contract is "finite garbage is don't-care", and
  the padding of a uniform tensor's cores must be finite. Garbage includes **derived containers**, not only the op's
  direct inputs -- the exact Hessian's tests also corrupt a hand-built shared companion's padded levels and every
  edge of the direction `θ̂`, including the corewise boundary-bond slots.
```

### 2.2 A new section, after "### 2. Garbage-padded inputs (mask-once robustness)" and before "## The stack matrix"

```
## Junk in the padding: where it is checked, and the rule for new code

The uniform layer's guarantee is G2: a function that holds the masks reads none of an input's padding, and every
output's padding is exactly zero. Since the sampling layer selects, the guarantee lives at three doors -- the engine
(`sampling_variables`), the oracle's `query` and `ut3_unscale_coordinates` -- which select every input on entry and
every output on exit. Everything else in the sampling layer hands its padded arrays to one of them. The risk is that
new code comes to rely on zero padding because every test fed it the library's canonical objects. Four things guard
against it:

1. **The doors' own tests**: every input of the engine junked alone and all together (`test_sampling_uniform.py`'s
   covering design with hostile junk, `TestJunkIsNeverRead`, `TestHeld`, `TestKpAtTTSlack`), the oracle's and the
   unscaling's junk rows, and the slow tier's junk matrix.
2. **The junk-in coverage test** (`tests/test_junk_coverage.py`): one case for every public name of the uniform
   sampling surface -- enumerated from `ut3_sampling.__all__`, `utv_sampling.__all__` and the three doors, so that a
   new name with no case fails -- and for a hand-written list of the frontend's entry points that take padded objects
   (the uniform tensor's and tangent's sampling methods, the uniform local model's operations, the optimizers on a
   uniform point). Each case calls the function twice, on clean inputs and on the same inputs with junk in every
   padded slot (`+inf`, `-inf`, `nan` in data, and in cores where a mask is held, so that a product is told from a
   selection; finite junk in the cores of code that masks by a product), and asserts the outputs bitwise equal and
   finite, and, where the row names its output's padding, that padding exactly zero (the engine's and the oracle's
   rows name none: their outputs are held equal to the clean run's); every real region is derived from the ragged
   inputs. A case that does not hold yet is a *known* row, with its reason, its fix and its owner.
3. **The shared helpers build hostile objects by default**: `UniformCase`, `_fits.uniform`, `_fits.frontend_batch`
   and `_derivative_data`'s packing put junk in the padding (`tests/_hostile.py`); a test whose subject is the zeros
   passes `junk=False`.
4. **The rule below**, for whoever writes new uniform code or a test of it.

**The rule for new uniform code and its tests.**

- **A function that takes uniform objects or packed data** either hands them to a door untouched, or selects their
  padding away itself (`where(mask, x, 0)`, never `x * mask` on data), or states "zero padding in" as its
  precondition in its docstring ("It holds no masks: ..."). Its outputs' padding is zero.
- **A new public name** of `ut3_sampling` or `utv_sampling`, or a new frontend entry point that takes padded objects,
  gets a case in `tests/test_junk_coverage.py` in the same change (the test fails for the first kind until it does;
  the second kind is the author's to add, and the reviewer's to ask for). A case is a few lines: the call on an
  `Env`.
- **A test of uniform code builds its inputs with the shared helpers, or puts junk in their padding itself**
  (`_hostile.packed`, `_hostile.point_pair`); one that calls `UniformTuckerTensorTrain.from_t3` or
  `PackedVectors.pack` directly gets the library's zeros, and so tests only the canonical case. It compares real
  slots (`unpack()`, the masks), never the padding of two objects made separately, and never builds its reference
  from the padded object it checks, nor finds the padding by `a == 0`.
- **Not covered automatically**, and so the reviewer's to ask about: a new module of uniform functions outside the
  two sampling modules (it is not enumerated); a test of an existing function written with the library's
  constructors (clean padding only); an edit on a path that neither a registered case nor a helper-built test runs.
```

**Changed after the sign-off** (2026-12-05, decision 186; part ABC's step `ABC4`): item 2's sentence on the
outputs ("bitwise equal, finite, and zero in their padding") made exact, as the registry's module docstring has
it: zero only where a row names its output's padding; the engine's and the oracle's rows name none. The reason:
the build reviewer's point that the sentence claimed more than the test asserts.

### 2.3 The checklist (`:160-171`): item 3 becomes

```
3. **garbage-padded-input** robustness (clean == dirty), for every uniform op: finite garbage where the op masks by a
   product (the rest of the uniform library), `inf`/`nan` where it selects (the sampling layer); its tests build
   their inputs with the hostile helpers (`tests/_hostile.py`) or junk them themselves. A sampling name or a frontend
   entry point that takes padded objects also gets a case in `tests/test_junk_coverage.py` (a new name of
   `ut3_sampling` / `utv_sampling` fails until it has one);
```

---

## 3. The test infrastructure: module docstrings in full

### 3.1 `tests/test_junk_coverage.py` (new)

The module docstring of `k7/proto/test_junk_coverage.py` (revision 2), as it stands; it also holds
`TestTheHelpersJunk` (design B's guard). `test_sampling_typed.py::TestTheTwinsWithJunk` (K5's `R8_item5`) is kept:
it compares the 19 twins with their ragged twins at a stack (`C = (2,)`, `K = (2,)`) under hostile junk; the registry
compares clean with junk, unstacked, and adds the frontend (review r2 S1).

### 3.2 `tests/_hostile.py` (new)

The module docstring of `k7/proto/_hostile.py` (revision 2), as it stands. Its functions: `rng` (a generator keyed to
the current test: its id and a counter reset when the test changes; S3), `junk_like` and `dirty` (an optional explicit
generator: the registry passes its own), `edge`, `packed`, `packed_vectors`, `point_pair`. `UniformCase`'s default
becomes `'hostile'`; `TestKpAtTTSlack`'s two negative controls build their own case with `junk='finite'` in the
control methods (m8), the class's `setUp` staying at the default.

### 3.3 The helpers' new keyword

`_fits.uniform(ragged, ux, sharing=None, junk=True)`, `_fits.frontend_batch(batch, x=None, junk=True)`,
`_derivative_data._packed(value, N, order=(), junk=True)`: each docstring gains "``junk``: junk in the padding of what
it packs (``tests/_hostile.py``); ``False`` for a test whose subject is the zeros". `UniformCase`'s `junk` default
becomes `'hostile'` (its docstring's "``junk`` (``junk_like``)" unchanged). The draft: `k7/helpers_hostile.py`.

## 4. The annotations

No `typ.Any` is added or removed in a signature K7 changes: `frame_form`, `_check_form`,
`_require_uniform_engine_arguments`, `_check_stacks`, `fitting._require_at_frame`, `fitting._sample_widths` and the
four backend rescalings keep their signatures. The new private `jets._require_sample_members` annotates its sample
`typ.Sequence[typ.Any]` (its members are what it checks: any object may arrive there).

## 5. Not written here

The tests' bodies (the note's §5 describes each; the prototypes are drafts); the opt-out reasons of each test node
(the note's §5.2 table gives each node's category and words); P19's pages (the equivalence contract's sentence on what
the padding may hold is already K5's; `testing_strategy.md`'s new sections are written here, so P19's line for that
page is done by K7; and the CHANGELOG lines: G-1 "Fixed" (released since 2026.2.0), naming both halves: the false
refusal, in safe mode, of a tangent whose frame differs only in its padding, and the silent acceptance, in unsafe mode
and under `jit`, of a tangent at a frame of other rank masks; the changed words of
§0, the new refusals F1 to F6).

## 6. Added after part D's sign-off (2026-12-05; the build review's minor): the guard's two docstrings in `fitting.py`

Step `k7/steps/stepD12_guard_texts.py`, texts only. Since part D the frontend local model's same-frame guard refuses
other core shapes, mode sizes or rank masks always, and only other values on the real slots by the numerical check.

- The module docstring. Before: "a step at a different frame raises the numerical same-frame guard (skipped under
  ``safety.unsafe()`` / a jax trace), like :py:class:`~t3toolbox.manifold.T3Tangent`." After: "a step at a different
  frame is refused by the same-frame guard, like :py:class:`~t3toolbox.manifold.T3Tangent`'s: other core shapes, mode
  sizes or rank masks always (a structural check, in safe mode, under ``safety.unsafe()`` and under a jax trace), other
  values on the real slots by a numerical check (made in safe mode, skipped under ``safety.unsafe()`` and a jax
  trace)."
- `LocalModel`'s class docstring. Before: "must be a tangent at :py:attr:`frame` (the same-frame guard, numerical,
  skipped under ``safety.unsafe()`` and a jax trace)." After: "must be a tangent at :py:attr:`frame`. The same-frame
  guard refuses other core shapes, mode sizes or rank masks always (a structural check, in safe mode, under
  ``safety.unsafe()`` and under a jax trace), other values on the real slots by a numerical check (made in safe mode,
  skipped under ``safety.unsafe()`` and a jax trace)."
