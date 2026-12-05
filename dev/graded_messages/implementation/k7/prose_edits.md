# K7's texts: the refusals, the library texts, the page section, the test infrastructure's docstrings

Written by the K7 implementer (plan phase, 2026-12-05), on `graded-messages` at `126b2b90` (the library is K6's
`e2dbba9b`). Every library text here is short and was run on a scratch copy of `git archive HEAD` (never the working
tree): the refusal rows by `k7/carried_today.py` (today's verdicts) and the prototype's checks named in each row; the
two test-infrastructure modules are the prototypes `k7/proto/_hostile_padding.py` and `k7/proto/test_junk_coverage.py`
(design drafts: where the builder or a reviewer finds better, the note's decisions say what must hold).

Sections: §0 every refusal K7 adds or changes; §1 every library text K7 writes or changes, in full; §2 the page
section (`docs/contributor/testing_strategy.md`), in full; §3 the docstrings of the test infrastructure; §4 the
annotations; §5 what is not written here.

Notation as in K5's and K6's prose: `<given>` is `packing._given`'s words (`one array (packed)`, `a tuple (ragged)`,
`a list (ragged)`, `a NoneType`, ...). Every row's named fix is run to its end by its test (note §5.1, item 9).

---

## 0. Every refusal K7 adds or changes

### The stores of a frame or a point, by their container (carried from K5: decisions 154 to 156) **(for the orchestrator: O2)**

`sampling_variables.frame_form` reads the layout off the first store (today, `:1867`) and nothing else of the others;
from K7 it also reads each other store's container, so that every reader of a frame (the engine and its 19 twins and
the ragged 18, the oracle, the geometry, the dense reference) refuses a mixed frame in the library's words before any
shape is read.

| row | where | condition | exception | words | fix run |
|---|---|---|---|---|---|
| F1 | `frame_form` (so the engine, every twin, the oracle, the geometries) | a uniform frame (`frame[0]` one array, six elements) one of whose stores `U`, `L`, `R` is not one array | `TypeError` (today: a list of padded slices of one shape **runs**, bitwise the supercore's call; ragged cores raise numpy's `ValueError` "inhomogeneous shape", or `IndexError` on numpy 1.22) | `sampling_variables: a uniform frame's stores are supercores, one array each (its layout is read off the first store, D); got <S> as <given>; stack padded slices with np.stack(<S>), and convert a ragged frame whole with ufv_conversions.t3frame_to_ut3frame` | `np.stack` of the padded slices: bitwise the supercore's call; the ragged frame converted whole: the ragged call per element |
| F2 | the same | a uniform point (`frame[0]` one array, four elements) whose `G` is not one array | `TypeError` (today as F1) | `sampling_variables: a uniform point's cores are supercores, one array each (its layout is read off the first, B); got G as <given>; stack padded slices with np.stack(G), and convert a ragged point whole with ut3_conversions.t3_to_ut3` | as F1 |
| F3 | the same | a ragged frame (`frame[0]` a tuple or a list, four elements) one of whose stores `U`, `L`, `R` is one array | `TypeError` (today: an array of `d` cores of one shape **runs**, read as `d` cores; a padded supercore runs where nothing reads the store, `'z'` reads `D` and `L` only, else numpy's `einsum` error) | `sampling_variables: a ragged frame's stores are tuples or lists of d cores (its layout is read off the first store, D); got <S> as <given>; for d cores of one shape pass tuple(<S>), and convert a uniform frame whole with ufv_conversions.ut3frame_to_t3frame` | `tuple(U)`: bitwise today's call; the uniform frame converted whole: its ragged twin |
| F4 | the same | a ragged point (two elements) whose `G` is one array | `TypeError` (today: numpy's `einsum` `ValueError`, or a run for `d` cores of one shape) | `sampling_variables: a ragged point's cores are tuples or lists of d cores (its layout is read off the first, B); got G as <given>; for d cores of one shape pass tuple(G), and convert a uniform point whole with ut3_conversions.ut3_to_t3` | as F3 |

`<S>` is the store's name: `U`, `L`, `R` on a frame (the engine's names; `D` is the first, never refused here), `G` on
a point (the frontend's names `B`, `G`; the engine's `D`, `L`). A `PackedVectors` as a store gets `<given>` `a
PackedVectors` (no store is ever one). Unchanged: a frame that is not a tuple or a list, or of a count that no layout
has, keeps today's `ValueError` (`frame_form`'s two rows; note D9).

**The test that pins today's behaviour changes knowingly** (`tests/test_ragged_sequences.py`,
`TestTheUniformBackend.test_a_store_given_as_a_sequence_of_cores`, written by K5 for this hand-over): it becomes the
four rows above, each with its whole message and its fix run; its docstring's "not yet refused" sentence goes.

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

### The frontend's rescalings: a sample member that is not an array (carried from K6: decision 168) **(for the orchestrator: O4)**

| row | where | condition | exception | words (was) | fix run |
|---|---|---|---|---|---|
| F5 | `fitting.probe_rescale_coordinates`, `fitting.apply_rescale_coordinates` (their reader `fitting._sample_widths`) | a member of the sample that is not an array or a number (`None`, a string, a list, a tuple, a dict): `packing._is_member`, the layer's rule for a member | `TypeError` (was: `None` and a string the shape's `ValueError`, "has shape ()"; a list or a tuple **ran**) | `<f>: sample (mode <i>) is one array (numpy or jax) of shape F_in_i+W+(N_i,); got a <type>` | the member as an array (`np.asarray`): the result equals the backend's |

The same sample given to `x.probe`, `x.apply` or `packing.check_vectors` is refused today with the checkers'
`TypeError` (`vectors[1] must be one array (numpy or jax) of shape W+(Ni,); got a list`), so the frontend's
rescalings were the one place a list member ran and `None` was a shape error (measured: note §2.8). A number keeps
F3's `ValueError` (K6, decision 168: a number is read as a 0-d array, only its shape is wrong).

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

The code, after the count check (`:1873`), before the return:

```python
    stores = 4 if counts[uniform, len(frame)] == 'manifold' else 2
    names = ('D', 'U', 'L', 'R') if stores == 4 else ('B', 'G')
    for name, store in zip(names[1:], frame[1:stores]):     # the first store gave the layout: each other one, its form
        if uniform and not is_ndarray(store):
            raise TypeError("sampling_variables: a uniform %s, one array each (its layout is read off the first%s); "
                            'got %s as %s; stack padded slices with np.stack(%s), and convert a ragged %s whole with %s'
                            % ("frame's stores are supercores" if stores == 4 else "point's cores are supercores",
                               ' store, D' if stores == 4 else ', B', name, packing._given(store), name,
                               'frame' if stores == 4 else 'point',
                               'ufv_conversions.t3frame_to_ut3frame' if stores == 4 else 'ut3_conversions.t3_to_ut3'))
        if not uniform and not isinstance(store, (tuple, list)):
            raise TypeError("sampling_variables: a ragged %s, tuples or lists of d cores (its layout is read off the "
                            'first%s); got %s as %s; for d cores of one shape pass tuple(%s), and convert a uniform %s '
                            'whole with %s'
                            % ("frame's stores are" if stores == 4 else "point's cores are",
                               ' store, D' if stores == 4 else ', B', name, packing._given(store), name,
                               'frame' if stores == 4 else 'point',
                               'ufv_conversions.ut3frame_to_t3frame' if stores == 4 else 'ut3_conversions.ut3_to_t3'))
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
    widths = dict(N=N, nD=np.shape(frame[0])[-2], nU=np.shape(frame[1 if len(frame) == 6 else 0])[-2],
                  rL=np.shape(frame[2 if len(frame) == 6 else 1])[-3], rR=np.shape(frame[3 if len(frame) == 6 else 1])[-3])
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

### 1.4 `fitting.py::_require_at_frame` (G-1, a bug found by the hostile default: note §2.3, D7)

Today it compares a uniform frame's supercores **unmasked** (`frame.data[:4]`), against `safety.frames_equal`'s stated
contract ("callers pass real content only -- a padded representation masks its supercores first") and against the
two siblings it says it mirrors (`UT3Tangent`'s guard and `stack_tangents`, `uniform_manifold.py:262-266`, `:821`), so
a trial tangent at a frame equal to the model's on its real slots and different in its padding is refused in safe
mode as "at a different frame". The docstring's last sentence and the first line of the body become:

```python
    ``T3Tangent``'s same-tangent-space guard. On the uniform layer the compare is on the four supercores masked first
    (``ufv_masking.ufv_apply_frame_masks``): the tangent space depends only on the real slots, so frames equal up to
    don't-care padding are the same frame, as in ``UT3Tangent``'s guard and ``stack_tangents`` (the full ``.data``
    carries the int-tuple ``shape``, which safety's array compare cannot take).'''
    a, b = ((ufv_masking.ufv_apply_frame_masks(frame.data), ufv_masking.ufv_apply_frame_masks(p.frame.data))
            if _is_uniform_frame(frame) else (frame.data, p.frame.data))
```

with `import t3toolbox.backend.ufv_masking as ufv_masking` among the module's imports (the structural shape compare
below it reads the masked supercores' shapes, which are the supercores' own).

### 1.5 The precondition of two raw functions, stated (G-3: the meta-test's prototype found them unstated)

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

### 1.6 Not changed, for the orchestrator (O3): the corewise retraction (G-2)

If the orchestrator rules O3 as "fix in K7", the one text is `backend/geometry.py::UniformCorewiseGeometryOps.retract`'s
docstring and body (the result selected with the geometry's masks); written by the builder from the ruling. As
recommended (hand on to Part 3), nothing changes in the library and the meta-test records the case (note §3.2).

---

## 2. The page section: `docs/contributor/testing_strategy.md`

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
## Hostile padding by default

A test whose inputs all come from the library's own constructors has zero padding everywhere -- `from_t3`,
`PackedVectors.pack`, `pack_vectors` and `pack_batch` all promise it -- and so cannot see code that has started to rely
on it. That is how the guarantee would erode: new code is written and tested against canonical inputs, and nothing
fails until a user's padding holds junk. So the suite does not wait for a test to remember: **every test runs with
junk in the uniform padding unless it says otherwise** (`tests/_hostile_padding.py`, installed by `tests/conftest.py`).
Two layers:

1. **What a test makes.** When test code calls a constructor of a uniform object or of packed data (a point, a frame,
   a tangent, a `PackedVectors`, a packed array, a packed batch), the result comes back with junk in its padding:
   finite junk in the supercores of a point, a frame or a tangent (the cores' contract), `+inf`, `-inf` and `nan` in
   packed data. The library calling the same constructors gets zeros, as it promises. So every test of a function
   downstream of the constructors -- a frontend method, a batch method, an optimizer -- runs it on junk.
2. **At the door of the mask-holders.** Every call of the engine on a uniform frame or point, of the oracle's
   `query` on one, and of `ut3_unscale_coordinates` gets `+inf`, `-inf` and `nan` written into the padding of every
   input it reads (a copy; the caller's arrays are untouched), whoever calls it: the twins, the frontend, the
   optimizers, the local model. These three hold the masks; this checks that they select every input, on every call
   the suite makes. A mask-holder that stops selecting one input fails the tests that use it, not only the
   dedicated junk tests.

The padding is read off each object's own masks and shape by the plugin's own table, never the engine's (a table
shared with the engine would leave unjunked the very slot a broken entry stops selecting). The junk is seeded by the
test's node id, so a failure reproduces alone and under xdist. Integer and boolean arrays never get junk; a jax tracer
is passed through untouched.

**When a test fails only under the default.** `T3TOOLBOX_HOSTILE_PADDING=off` runs without it, `=finite` with finite
junk everywhere: if the test passes then, the junk is the cause. Then it is one of four things, and only the last is
an opt-out:

- **The library reads the padding**: a real bug (the first measurement found one, a same-frame guard comparing
  unmasked supercores). Fix the library.
- **The test compares padding** of two objects made separately (each has its own junk): compare the real slots
  (`unpack()`, or the masks), or the represented values.
- **The test builds its reference from the uniform object** it checks (a sum over a whole packed array, a zero
  found by `a == 0`): build it from the ragged objects, or read the padding off the shape, never off the values.
- **The test's subject is the zeros**, and it opts out with `@canonical_padding('<category>: <why>')` on the method
  (or `with canonical_padding('...'):` around the lines). The categories are three: `canonical output` (it asserts
  the zero padding a constructor returns), `precondition` (its subject is a raw primitive whose stated precondition
  is zero padding in: `affine_jet`, `probe_data_metric`, the backend batch's `data_metric` on a packed batch),
  `negative control` (it removes a mask on purpose, and junk of the default's kind would fail its check on the junk
  itself, not on the missing mask). Any other reason is refused when the test module is imported.

## The junk-in coverage meta-test

The hostile default runs what the suite happens to call. `tests/test_junk_coverage.py` makes sure every public name
of the uniform sampling surface, and of what is downstream of it, is accounted for: it enumerates the names (the
`__all__` of the sampling modules, the public methods of the uniform classes) and fails on any name in no bucket,
and on any bucket entry that is no longer a public name. A new public function therefore fails the suite until it
is registered:

- a **junk case** (`CASES`): the same call on inputs equal but for their padding (zeros, then junk in every padded
  slot: finite in cores, `inf` and `nan` in data and wherever the sampling layer selects), every output equal in
  shape, dtype and value (`array_equal`: a signed zero equals zero) and finite, and every output's padding exactly
  zero, read by the output's type (a packed array by its mode sizes; a supercore pair or a tangent by its masks; a
  `PackedVectors` by its own; a number has none);
- a **precondition** (`PRECONDITION`): a raw function that holds no masks; its docstring states the precondition
  ("It holds no masks: ... zero padding in"), checked by the test, and a case runs it on zero padding and checks
  its output's padding is zero;
- **canonical** (`CANONICAL`): a constructor from the ragged form (nothing padded in); a case checks its output's
  padding is zero;
- **no padded input** (`RAGGED`, `STRUCTURE`): the ragged layer's functions, which refuse a packed array, and the
  readers of structure (shapes, forms, records);
- **known** (`KNOWN`): a case that does not hold yet, with its reason and the work that owns it; it runs, its real
  slots must agree, and it fails when its padding becomes zero, saying to move it to `CASES`;
- **the backlog** (`BACKLOG`): the rest of the uniform library, whose junk-in audit is not yet done (a possible Part
  3). Registering a name here says so in the review.

A case is a few lines (an `Env` of inputs with and without junk is shared by all of them). Register it in the same
change that adds the function.
```

### 2.3 The checklist (`:160-171`): item 3 becomes

```
3. **garbage-padded-input** robustness (clean == dirty): the suite's hostile default runs every test on junk, and
   the op gets a junk case in `tests/test_junk_coverage.py` (or a bucket with its reason) -- the meta-test fails
   until it has one;
```

---

## 3. The test infrastructure: module docstrings in full

### 3.1 `tests/_hostile_padding.py`

The module docstring of `k7/proto/_hostile_padding.py`, as it stands (the prototype is its text). Its public names:
`canonical_padding` (a `contextlib.ContextDecorator`; its reason validated at construction), `CATEGORIES`, `install`,
and the hook `pytest_runtest_setup` (the seed's node id), which `conftest.py` imports.

### 3.2 `tests/conftest.py`: the module docstring gains a second paragraph

```
**Junk in the uniform padding, by default.** Every test runs with junk in the padding of the uniform objects and
packed data it makes, and of every input of the sampling layer's mask-holders (``_hostile_padding.py``, installed
here; ``docs/contributor/testing_strategy.md``, "Hostile padding by default"). A test whose subject is the zeros opts
out with ``@canonical_padding('<category>: <why>')``; ``T3TOOLBOX_HOSTILE_PADDING=off`` (or ``=finite``) runs a whole
session without it (or with finite junk only).
```

and two lines at its end:

```python
import _hostile_padding                                              # noqa: E402  (after the guard above)
from _hostile_padding import pytest_runtest_setup                    # noqa: E402,F401  (the seed of each test)

_hostile_padding.install()
```

### 3.3 `tests/test_junk_coverage.py`

The module docstring of `k7/proto/test_junk_coverage.py`, as it stands.

---

## 4. The annotations

No `typ.Any` is added or removed in a signature K7 writes or changes: `frame_form`, `_check_form`,
`_require_uniform_engine_arguments`, `fitting._require_at_frame`, `fitting._sample_widths` keep their signatures.

## 5. Not written here

The tests' bodies (the note's §5 describes each; the prototypes are drafts); the opt-out reasons of each test node
(the note's §5.2 table gives each node's category and words); P19's pages (the equivalence contract's sentence on what
the padding may hold is already K5's; `testing_strategy.md`'s new sections are written here, so P19's line for that
page is done by K7).
