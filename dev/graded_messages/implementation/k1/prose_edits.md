# K1: the library prose that is rewritten, before and after

Implementer (the second), 2026-11-25, for `K1_DESIGN_NOTE.md` §10. Line numbers are in the working tree with K0 built.
Each text describes the code **after K1** (nothing about K2 to K7). Where part 0 builds a transitional text (the batch
before its two weights), it is the final text with today's sentences on the one weight kept; the part's handover
shows it. Doctest outputs marked `<to be pasted>` are filled from a run during the build, never by hand; the rest
of each example is the draft.

**Status (revision 2, after round 1):** part 0's texts (§1) and part 1's (§6) in full, the round-1 fixes in (the
missing-`sample` example, `flat_draw`'s and `_require_draw`'s texts, the docstrings of `mc_sgd` and `adam`, the frontend
guards, the engine's `full_weight` entry, `check_data`'s O3 sentence, the `ω` lines of `backend/optimizers.py`). Parts 2
to 5 stay listed changes for the design sign-off; each is completed in full and reviewed before its part is built.

**Status (2026-12-01, the ninth implementer), part 5's prose in full, for review:** §9 (the four one-weight functions
and their helpers deleted with every text that names them; the fixed substitutions of the docstring-only modules; the
exemplar of `signature_style.md`; the tests' texts; the pages for P19), against `ff31188e`, built on the scan
`k1/part5_sites.py`. §9 supersedes §5; §9.10 lists what I corrected in §5 and §7. The plan is `K1_part5_PLAN.md`.

**Status (2026-12-01, the sixth implementer), part 4's prose in full, for review:** §8 (the fitting layer, the
translation, the pages whose doctests build a weighted batch, and the account of how part 2's red turns green),
written against the working tree with part 3 built. §8.2 supersedes §4; §8.1 completes §1.2 to §1.7 for part 4
(the corrections are listed there). `K1_part4_PROSE_NOTE.md` has the decisions and the points for the orchestrator.

**Status (2026-12-01), part 3's prose revised after round 1** (`K1_part3_PROSE_REVIEW_r1.md`, NOT YET; answers in
`K1_part3_PROSE_RESPONSE_r1.md`): the seven findings folded into §2, §7; the revised examples rerun on the prototype.

**Status (2026-12-01, 02:57 CT), part 3's prose in full, for review** (the fifth implementer): §2 rewritten whole,
before and after against the working tree (part 2 built), its examples run on a throwaway prototype, its mathematics
checked by `k1/part3_check_math.py`; what changed in the fourth implementer's half is listed in each section and in
`K1_part3_PROSE_NOTE.md`. §5 and §7 gain what parts 4 and 5 must change in part 3's texts. Not reviewed.

**Status (2026-12-01, 02:35 CT), part 3's prose round started by the fourth implementer:** §2.0 (carried from part
2's review), §2.2 (the three metrics), §2.5 (`check_data`), §2.6 (what part 3 turns red, the files it touches) and
`derivative_block_weight_to_taylor` in full; NOT YET in full: §2.1's "Before" and the walk-through's two
parenthesised pieces, §2.3 (the four converters), §2.4's two `prepare_*` (each section's status line says what
remains). Not reviewed.

**Status (2026-11-26, 01:25 CT):** part 2's texts (§3) in full, with the predicted red of part 2 (§3.11); not yet
reviewed. Parts 3 to 5 are still listed changes.

**Status of the first draft (2026-11-25), for the record:** part 0's texts (§1) in full; part 3's module docstring of `jets` and the
docstrings of `probe_data_metric`, `derivative_block_weight_to_taylor` in full, the other new functions of part 3 as
today's texts with the changes listed (§2); the engine's parameter entries and module-docstring sentences (§3);
`uniform_fitting`'s module docstring and `pack_batch` (§4); the fixed substitutions of part 5 (§5). Not yet: part 1's
reference texts (`sampling_definitions`' module paragraphs and the docstrings of `w_tilde`, `f`, `r_block_sumsq`,
`Jp_norm_sq`), which change by the same substitution as the engine's (one weight to two, the rule of note §4.1).

---

## 1. Part 0: the batch knows its kind

### 1.1 `t3toolbox/backend/fitting.py:1-15`, the module docstring

Before:

    '''The least-squares oracle and its batch: what the optimizers ask of the data.

    A fit is ``f = 1/2 <M r, r>`` with ``r = z(x) - y`` the residual of a sampling kind (probe, apply or entries) at
    a jet shape ``order``, and ``M`` the batch's data metric. :py:class:`LeastSquaresOracle` (the kind and the order,
    a frozen description with no arrays) answers what an optimizer asks at a frame or a corewise point (``f``,
    ``g``, ``Jp``, ``JtJp``, ``Kp``, the block sums, ...) through one call of the engine
    :py:func:`~t3toolbox.backend.sampling_variables.sampling_variables`, and checks, draws from and counts a batch.
    :py:class:`LeastSquaresBatch` holds the data, arrays only: the sample, ``y``, the weight, the minibatch scale and
    the drawn indices. What the oracle returns is bare, before any projection: ...

After (the rest of the docstring unchanged, its lines as they are; the one line that holds the new sentence's end
is split after "before any" so that the next line, "projection: ``Jp = 𝒥p``, ``g = 𝒥ᵀ(M r)`` and", ends where
today's does and the lines after it stay byte for byte):

    '''The least-squares oracle and its batch: what the optimizers ask of the data.

    A fit is ``f = 1/2 <M r, r>`` with ``r = z(x) - y`` the residual of a sampling kind (probe, apply or entries) at
    a jet shape ``order``, and ``M`` the batch's data metric. :py:class:`LeastSquaresBatch` holds the measurements:
    their kind and jet shape (static), the sample, ``y``, the block weight and the full weight, the minibatch scale and
    the drawn indices; it checks itself against a model, draws from itself, counts its samples and applies its data
    metric. :py:class:`LeastSquaresOracle` is the objective's rule, with no fields: it answers what an optimizer asks
    at a frame or a corewise point (``f``, ``g``, ``Jp``, ``JtJp``, ``Kp``, the block sums, ...) on a batch, through
    one call of the engine
    :py:func:`~t3toolbox.backend.sampling_variables.sampling_variables`. What the oracle returns is bare, before any
    projection: ``Jp = 𝒥p``, ``g = 𝒥ᵀ(M r)`` and
    ``JtJp = 𝒥ᵀ M 𝒥p``, ... (unchanged)

### 1.2 `LeastSquaresBatch`, the class docstring (`backend/fitting.py:69-83`)

Before: quoted in the file (it says "arrays only", "Checked by `LeastSquaresOracle.check_batch`").

After (part 4's final text). **Part 0's interim text** (round 2, finding 15) keeps today's sentences on `y` and on
`weight` (each axis 1 or `z`'s size), with the kind, the order, keyword-only fields and `check` / `take` /
`n_measurements` as below; the `y` sentence ("exactly `z`'s shape; only its `C` axes may be 1") arrives in part 2 (the
engine) and `check`'s in part 3 (`check_data`), each with the part that makes it true:

    """The measurements of a least-squares fit: their kind and jet shape, the sample, the data and the weights.

    A registered pytree: ``kind`` and ``order`` are static (jax ``aux_data``: a compiled program is for one kind and
    one jet shape, the same for every draw of a fit), every other field a leaf (``None`` allowed). Every field after
    ``y`` is keyword-only, so that no positional call puts a scale in a weight:
    ``LeastSquaresBatch('probe', (2,), ww, y, block_weight=b)``.

    - ``kind``: ``'probe'``, ``'apply'`` or ``'entries'``; ``order``: the jet shape of the sample and the data, a
      tuple of nonnegative integers (``()`` for no jets; the entries kind takes ``()`` only). Both are checked when the
      batch is made, and ``order`` is kept as Python ints.
    - ``sample``: the input jets ``ww`` (probe, apply: ``len=d``, ``elm_shape=F_in_i+W+(Ni,)``, or packed
      ``(d,)+F_in+W+(N,)``, :py:func:`~t3toolbox.backend.uniform_fitting.pack_batch`), or the integer ``index``
      ``(d,)+W`` (entries).
    - ``y``: the data, exactly ``z``'s shape with the model's stack ``C``: probe ``F+W+C+(Ni,)`` per mode, apply
      ``F+W+C``, entries ``W+C``. Only its ``C`` axes may be 1 (data shared by a stack of models); a ``y`` the same for
      every sample is not a dataset.
    - ``block_weight``: one number per block, a mode at a slot (probe, ``(d,)+F``), a slot (apply, ``F``) or all of
      the data (entries, ``()``); the same array on both layers. ``full_weight``: one number per measured number,
      ``z``'s shape, each ``W`` and ``C`` axis 1 or full (a weight the same for every sample has ``W`` axes of 1).
      ``None`` is ones. The metric is ``M = gamma * block_weight**2 * full_weight**2`` (:py:meth:`data_metric`).
    - ``minibatch_scale``: ``gamma``, ``n / b`` on a batch drawn by :py:meth:`take`, ``None`` (one) on a full batch;
      ``drawn_indices``: the flat sample indices a draw took, relative to the batch it was taken from.

    The arrays are checked against a model by :py:meth:`check`, which the frontend calls where a batch enters; the
    engine checks what it reads on every query.

    Examples
    --------
    >>> import numpy as np
    >>> from t3toolbox.backend.fitting import LeastSquaresBatch
    >>> ww = [np.ones((10, N)) for N in (4, 5, 6)]                            # W = (10,)
    >>> batch = LeastSquaresBatch('apply', (), ww, np.zeros(10))
    >>> print(batch.kind, batch.order, batch.n_measurements)
    <to be pasted>

    A batch made without its kind and jet shape fails at once (here on the missing third argument; with more
    positional arguments, on the kind):

    >>> LeastSquaresBatch(ww, np.zeros(10))                                   # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    TypeError: LeastSquaresBatch.__init__() missing 1 required positional argument: 'sample'

(the line to be pasted from the run on the project's Python, 3.11; `+IGNORE_EXCEPTION_DETAIL` covers the floor's
`__init__() missing ...`)
    """

### 1.3 `LeastSquaresBatch.data_metric` (`backend/fitting.py:95-116`)

After (part 4; part 0 keeps today's text):

    """The data metric of this batch, ``M r = gamma * block_weight**2 * full_weight**2 * r``: the metric of its kind
    (:py:func:`~t3toolbox.backend.jets.probe_data_metric`, ``apply_data_metric``, ``entries_data_metric``) with the
    batch's order, weights and minibatch scale. The call that cannot forget the scale of a drawn batch.

    >>> import numpy as np
    >>> from t3toolbox.backend.fitting import LeastSquaresBatch
    >>> y = np.ones((3, 4))                                             # apply: F + W, F = (3,), W = (4,)
    >>> batch = LeastSquaresBatch('apply', (2,), None, y, block_weight=np.array([1.0, 2.0, 3.0]),
    ...                           minibatch_scale=0.5)
    >>> print(batch.data_metric(y)[:, 0].tolist())                     # 0.5 * block_weight**2 * r, slot by slot
    <to be pasted>
    """

### 1.4 `LeastSquaresBatch.check` (from `LeastSquaresOracle.check_batch`, `backend/fitting.py:447-474`)

After:

    '''Check this batch structurally against a model's mode sizes ``shape`` and stack ``stack_shape`` (``C``; ``()``
    for an unstacked model); raise a ``ValueError`` naming what is wrong. The sample against the jet shape and
    ``shape`` (:py:func:`~t3toolbox.backend.jets.check_sample`); ``y`` exactly ``z``'s shape but for ``C`` axes of 1
    (:py:func:`~t3toolbox.backend.jets.check_data`); the full weight ``z``'s shape but for ``W`` and ``C`` axes of 1;
    the block weight exactly the block shape. Data of a stacked model checked without its ``stack_shape`` fail by
    rank. A checker: the oracle's ``query`` does not call it; the frontend does, where a batch enters. On the ragged
    form (check before packing).

    >>> import numpy as np
    >>> from t3toolbox.backend.fitting import LeastSquaresBatch
    >>> ww = [np.ones((10, N)) for N in (4, 5, 6)]                            # W = (10,)
    >>> LeastSquaresBatch('apply', (), ww, np.zeros((10, 1))).check((4, 5, 6), stack_shape=(2,))   # one y for C = (2,)
    >>> LeastSquaresBatch('apply', (), ww, np.zeros((10, 3))).check((4, 5, 6), stack_shape=(2,))
    ... # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: the data y of the apply kind has shape (10, 3); ...
    '''

(Part 0's text is today's `check_batch` text with the batch's own kind and order: "the data and the weight against
the sample and the model's stack ``stack_shape`` (``check_data``, ``check_weight``: each of the type of ``z``, every
axis 1 or ``z``'s size)"; part 3 brings `y`'s sentence, part 4 the two weights'.)

### 1.5 `LeastSquaresBatch.take` (from `LeastSquaresOracle.take`, `backend/fitting.py:500-534`)

After (the first paragraph as today with "``batch``" read as "this batch"; the second paragraph):

    The data ``y`` and the full weight are drawn alike: ``y`` (exact on ``W``) and a full weight with a full ``W``
    axis are broadcast to the batch's ``W``, flattened and gathered at ``indices``; a full weight whose every ``W``
    axis is 1 (the same for every sample) keeps one axis of 1 in their place, with no gather. The block weight is
    constant over the samples and passes through. So a weight per sample is drawn with its samples, and a weight per
    slot stays one per slot.

The examples as today, on the method: `sub = batch.take(np.array([0, 3]))`, `per_sample = dc.replace(batch,
full_weight=np.arange(10.0))` (part 0: `weight=`).

### 1.6 `LeastSquaresBatch.n_measurements` (a property)

    '''The number of samples, ``prod(W)``: the population a draw takes from (:py:func:`~t3toolbox.backend.optimizers.flat_draw`).'''

### 1.7 `LeastSquaresOracle`, the class docstring (`backend/fitting.py:291-360`)

Before: quoted in the file. Its first two paragraphs name "the kind and the order" as the oracle's fields and its
examples construct `LeastSquaresOracle('probe', order=(1,))`.

After, the first two paragraphs (the rest, from "**The block sums**", unchanged but for "each batch's own weight" →
"each batch's own weights", part 4):

    """The least-squares oracle: ``f = 1/2 <M r, r>`` with ``r = z(x) - y`` and ``M`` the batch's data metric
    (:py:meth:`LeastSquaresBatch.data_metric`), and what an optimizer asks of it at a frame, through one call of the
    engine.

    It is the objective's rule and has no fields (value-hashed, it rides as jax ``aux_data``); the measurements, their
    kind and their jet shape are its batch's, a :py:class:`LeastSquaresBatch`. ...

(then today's paragraph on `query`, the scale, `f_resolution`, unchanged.) The examples:

    >>> oracle = LeastSquaresOracle()
    >>> batch = LeastSquaresBatch('probe', (1,), affine_jet(ww, pp), target.probe(affine_jet(ww, pp), (1,)))
    >>> (f, g), held = oracle.query(frame, batch, ('f', 'g'))

and the trap (input jets read with `order=()`) is stated on the batch: "a batch made with `order=()` from input jets
passes every check of shapes ...", the three queries as today with `LeastSquaresBatch('probe', (), ...)` and
`LeastSquaresBatch('probe', (1,), ...)`.

### 1.8 The `Oracle` protocol (`backend/optimizers.py:181-210`)

Before, the first and last paragraphs:

    An oracle is a frozen description with no arrays (it rides as jax ``aux_data``; value-hashed); its data are its
    ``batch``, which the optimizers pass through unread (``None`` for an oracle with no data). ...

    **Optional members** ``check_batch(batch, shape, stack_shape=()) -> None`` (O-29): the structural checker of a
    batch against the mode sizes ``shape`` and the model's stack of base points ``stack_shape`` (``C``; ``()`` for an
    unstacked model), which the frontend calls, always with the model's ``stack_shape``, where a batch enters when the
    oracle has one, and nothing about the batch otherwise; and
    ``n_measurements(batch)`` with ``take(batch, indices)``, the default draw of ``mc_sgd`` and ``adam``
    (:py:func:`flat_draw`), which without them need a ``draw``.

After:

    An oracle is a frozen description with no arrays (it rides as jax ``aux_data``; value-hashed); its data are its
    ``batch``, which the optimizers pass through unread (``None`` for an oracle with no data), with one exception, the
    default draw below. ...

    **What a batch may have** (O-29; the least-squares batch has all three): ``check(shape, stack_shape=()) -> None``,
    the structural checker of the batch against the mode sizes ``shape`` and the model's stack of base points
    ``stack_shape`` (``C``; ``()`` for an unstacked model), which the frontend calls, always with the model's
    ``stack_shape``, where a batch enters; and the property ``n_measurements`` with ``take(indices)``, which the
    default draw of ``mc_sgd`` and ``adam`` calls (:py:func:`flat_draw`): a batch without them needs a ``draw``. An
    oracle that reuses :py:class:`~t3toolbox.backend.fitting.LeastSquaresBatch` reads the kind and the jet shape off it.

### 1.9 `flat_draw` (`backend/optimizers.py:625-641`; O1 ruled)

    """The **default** minibatch draw: a uniform random subset of ``min(batch_size, n)`` of the ``n`` samples
    (``batch.n_measurements``), flat across the whole sample stack ``W``, as ``batch.take(indices)`` returns it: for
    the least-squares batch a batch with ``minibatch_scale = n / b`` and the ``drawn_indices``. Returns
    ``draw(rng) -> batch``, which calls ``rng.choice(n, size=min(batch_size, n), replace=False)`` once per draw. A user
    may pass **any** ``draw`` instead (slice ``W``, importance-sample, ...), returning a batch of the same kind and jet
    shape as the full batch: the backend does not check it (the frontend optimizers do). Host numpy indices; on a jax
    batch the gather runs on device (the optimizer never compiles the draw, only the step)."""

`_require_draw`'s docstring:

    """Structural, at entry: without a ``draw`` the batch needs ``take(indices)`` and the property
    ``n_measurements`` (an int), the default draw (:py:func:`flat_draw`); else a ``ValueError``, which says so when
    ``n_measurements`` is a method (a batch written before it became a property)."""

The comments of the `draw` parameter of `mc_sgd` and `adam` (`:1233`, `:1283`): `# custom draw(rng) -> a batch;
None = flat_draw(batch, batch_size)`. Their docstrings (finding r1-7c): `mc_sgd` (`:1243`) "(``draw(rng)``; by
default :py:func:`flat_draw`, which needs an oracle with ``take``, else a ``ValueError`` at entry)" becomes
"(``draw(rng)``, which returns a batch of the full batch's kind and jet shape; by default :py:func:`flat_draw`, which
needs a batch with ``take`` and ``n_measurements``, else a ``ValueError`` at entry; a draw's batch is not checked
here, the frontend checks it)"; `adam` (`:1295`) "(the regularizer unscaled; an oracle without ``take`` needs a
``draw``)" becomes "(the regularizer unscaled; a batch without ``take`` and ``n_measurements`` needs a ``draw``, whose
batches, of the full batch's kind and jet shape, are not checked here)".

### 1.10 `make_newton_display` (`optimizer_display.py:549-601`)

Two sentences change. "The layout of the printed table follows the oracle's ``order`` (...; an oracle without one:
axes labelled by position)" becomes "follows the batch's ``order`` (...; a batch without one: axes labelled by
position)". After "**Each table is under its own batch's weight**: ..." (part 4: "weights") one sentence is added:

    A ``val_batch`` of another kind or jet shape than ``batch`` raises a ``ValueError`` at once: its table would set two
    different quantities side by side.

### 1.11 The frontend

- `t3toolbox/fitting.py:589-600`, `prepare_batch`'s docstring: "``oracle.check_batch(batch, x.shape,
  stack_shape=x.stack_shape)`` when the oracle has it" becomes "``batch.check(x.shape, stack_shape=x.stack_shape)``
  when the batch has it"; "a ``LeastSquaresBatch`` packed with :py:func:`pack_batch`" stays. `_is_packed`'s: "Whether
  a least-squares batch is already packed for the uniform layer (its sample a supercore, not a list)" stays.
- `t3toolbox/fitting.py:660`, `local_model`'s docstring: "It checks the batch (``batch.check``, when the batch has
  it)".
- `t3toolbox/optimizers.py:10`, the module docstring: "(1) checks the batch (``batch.check`` on a ragged batch, when
  the batch has it; structural, before any work)".
- `t3toolbox/optimizers.py:331`, `:354` (`mc_sgd`, `adam`): `oracle,  # the objective` and `batch,  # its full data
  (with n_measurements / take for the default draw)`.
- `t3toolbox/optimizers.py:343-344`, the frontend `mc_sgd`'s docstring (and `adam`'s, which points to it): "A custom
  ``draw(rng)`` returns a batch (ragged; it is packed for a uniform ``x0``)" becomes "A custom ``draw(rng)`` returns a
  batch of the full batch's kind and jet shape, checked on each draw (another raises a ``ValueError``); ragged, it is
  packed for a uniform ``x0``".
- `_frontend_draw`'s docstring (`t3toolbox/optimizers.py:117-118`): "Each batch a user's draw returns is compared with
  the full batch, its kind and its jet shape (structural, two tuples per draw: a draw of another kind or order would
  fit another objective), and for a uniform x0 packed (not re-checked each step)."
- The frontend `newton_cg`: the comment of `val_batch` (`:450`) `# optional validation batch, of batch's kind and
  order -> a train|val table`; its docstring (`:529-530`) "pass ``val_batch`` (a batch for the same oracle)" becomes
  "pass ``val_batch`` (a batch of the same kind and jet shape as ``batch``; another raises a ``ValueError`` at entry)".

---

## 2. Part 3: `backend/jets.py`

**Status (2026-12-01, the fifth implementer): in full, for review.** Every text of part 3, before and after, against
the working tree (part 2 built, not committed; `jets.py` line numbers are that tree's). The function docstrings, the
module docstring's examples and the signatures were run against a throwaway prototype of part 3's functions in scratch
(`scratchpad/implementer5/proto_jets.py`, not the library) and every expected output below is that run's; each is still
**to be pasted from the build's run**, which is the record. The mathematics each text states is checked by
`k1/part3_check_math.py` (dense loops; its check 8 runs the prototype against them). What I changed in the fourth
implementer's half, and why, is listed at the end of each section and in `K1_part3_PROSE_NOTE.md`.

The general rules of this section: each "after" is true of the tree after part 3 and of nothing later (the forms are
today's; the one-weight functions `data_metric`, `blocks_to_weight`, `derivative_weight_to_taylor_weight`,
`prepare_derivative_data` and `check_weight` stay, with their texts, and are called neither removed nor deprecated).
Lines not shown are unchanged byte for byte. A docstring of a new function has no "before": its source is named.

### 2.0 Carried from part 2's review, decided: `_metric` becomes the one place in part 3

`K1_part2_REVIEW_r1.md` finding 1 and the ruling left to this round whether part 3 writes `_metric`'s "one place"
sentence (it may if part 3 removes the dual-jet pair and routes `data_metric` through `_metric`). **Decided: part 3
does, and writes it** (decision P3-1 of the note):

- `data_metric`'s loop calls `_metric(r_X, None, omega_X, minibatch_scale, xnp)` after its `_check_pair`, in place
  of its own cast, `_omega_squared(...) * r_X` and scale. Bitwise the same, dtype included: both read the dtype from
  `r_X` and the weight, cast `r_X` and the weight to it, form `w * w` in it, multiply, then cast the scale to it and
  multiply last (the fifth reviewer's dtype matrix, `K1_part2_REVIEW_r1.md` §3 and §9, found the two bitwise equal on
  every single-weight pairing). `data_metric`'s docstring does not change.
- The dual-jet pair goes in part 3, so `_omega_squared` loses its last caller and is deleted with its docstring.
- The new converters' divisor is `_metric` of ones, the diagonal of `M` (`_metric(xnp.ones((1,) * jet.ndim,
  dtype=jet.dtype), block, full, None, xnp)`): bitwise `b*b * f*f` (a product with 1.0 is exact), in the dtype the
  metric's rule gives, and no second place squares a weight.
- Then the sentence is true but for the dense reference `sampling_definitions`, which squares the weights by its own
  code on purpose (it must share no code with the engine it checks), so the sentence names it.

`_metric`'s header comment and docstring after part 3 (the lines between those shown, from "``r_X`` (a mode's row
``F``" to "when both are given; then ``* r_X``; ..." , unchanged). Before, as built in part 2:

```python
def _metric(                                                # the data metric of the two weights
        r_X:      NDArray,                                  # one array of r: a mode F+W+[K]+C+(Ni,); packed
                                                            #   (d,)+F+W+[K]+C+(N,); apply F+W+[K]+C; entries W+[K]+C
        block_X:  typ.Optional[typ.Union[NDArray, float]],  # on r_X's leading axes: F | (d,)+F | (); None = ones
        full_X:   typ.Optional[NDArray],                    # r_X's rank, each axis 1 or r_X's size; None = ones
        gamma:    typ.Optional[typ.Union[float, NDArray]],  # a number or a 0-d array; None = 1
        xnp,
) -> NDArray:                                               # gamma * (block_X**2 * full_X**2) * r_X: r_X's shape
    '''``gamma * (block_X**2 * full_X**2) * r_X`` for one array of ``r``: the data metric of the two weights, as the
    engine's steps apply it. ``block_X`` is the block weight's part for
    ``r_X`` (a mode's row ``F``, the whole table ``(d,) + F`` against a packed ``r_X``, the table ``F`` for apply, the
    number for entries), reshaped here onto ``r_X``'s leading axes (left-aligned: its axes are the first of
    ``r_X``'s, every axis after them 1); ``full_X`` has ``r_X``'s rank, each axis 1 or ``r_X``'s size, and is read
    by position. **The dtype:** the result's dtype is the lowest floating precision of ``r_X`` and every weight
    given (the absorbing rule; the default float when none is floating; on jax, capped at jax's own float); ``r_X``
    and each given weight are cast to it, and each square is formed in it; the product ``block**2 * full**2`` only
    when both are given; then ``* r_X``; ``gamma`` last, cast to that dtype (it does not raise it). ``None`` is ones
    for either weight and 1 for ``gamma``. It checks nothing: its caller checks (the engine, on entry). Values in a
    packed ``r_X``'s padding come back multiplied by the weights; masking them is the engine's.'''
```

After, the header line and the changed lines (line 1 of the docstring keeps its first half; its second line and a
third short one carry the new sentence, so that the old line 3 and those after it stay byte for byte; the last two
lines are re-filled from the "callers" sentence on):

```python
def _metric(                                                # the data metric's one formula
    '''``gamma * (block_X**2 * full_X**2) * r_X`` for one array of ``r``: the data metric's one formula, the only
    place in the library where the weights are squared and multiplied (the dense reference, which must share no
    code with what it checks, reads them by its own). ``block_X`` is the block weight's part for
    ...
    for either weight and 1 for ``gamma``. It checks nothing: its callers check (the engine on entry; the metrics,
    the dual-jet converters, whose divisor is ``_metric`` of ones, the diagonal of ``M``, and :py:func:`data_metric`
    of this module). Values in a packed ``r_X``'s padding come back multiplied by the weights; masking them is the
    engine's.'''
```

(`sampling_steps._weighted_sum`'s "formed by ``jets._metric``, the library's one place for it", written in part 2,
was not true on part 2's tree, where `data_metric` and the pair still squared through `_omega_squared`; it becomes true
with this, and needs no edit. **Settled so** (the orchestrator, after round 1, finding 6): ruling 50's item on
`_weighted_sum` is settled without an edit. §5's carried note, "unless part 3 wrote it already", is now settled: part 5
has nothing to add to `_metric` but taking `data_metric` out of its callers.)

### 2.1 The module docstring (`jets.py:5-153`)

Before, the prose part (`jets.py:5-65`; quoted exactly, indented four spaces here):

    """Jets of the sampling outputs: the dual jet, derivative data, the input jets, and the checkers of a sample, its data
    and its weight.

    A **jet** here is what a sampling function returns with a jet shape ``order = (n_1, ..., n_m)``: the Taylor
    coefficients of its output as a polynomial in the jet variables ``s_1 ... s_m``, on the box ``F = (n_1 + 1, ...,
    n_m + 1)``, the coefficient of ``s_1^k_1 ... s_m^k_m`` at the multi-index ``k`` of ``m`` leading jet axes. With no
    jets, ``order = ()``, there are no jet axes, ``F = ()``. The jet shape is a tuple, always: an integer is not one and
    raises. An object "of the type of ``z``" is one output of a sampling kind: for ``'probe'`` a ``len=d`` tuple or list,
    one array of shape ``F + W + C + (Ni,)`` per mode; for ``'apply'`` one array of shape ``F + W + C``; for
    ``'entries'``, which has no jets, one array of shape ``W + C`` (``C`` the model's stack of base points, ``()`` for an
    unstacked model). The data ``y`` of a fit, the residual ``r = z - y`` and the weight follow that type.

    **``kind`` says which type an object is of**, in every function that works on one; the object itself is never
    looked at to decide it. For ``'probe'`` the functions that compute (:py:func:`jet_to_dual_jet`,
    :py:func:`dual_jet_to_jet`, :py:func:`derivatives_to_taylor`, :py:func:`taylor_to_derivatives`,
    :py:func:`prepare_derivative_data`) go over the modes along the first axis of the object and return a tuple, one
    array per mode. So a tuple, a list, and an array packed for the uniform layout, ``(d,) + F + W + ... + (N,)``,
    are all taken mode by mode, and the packed array gives what ``tuple(packed)`` gives (``xnp.stack`` packs the
    result again). For ``'apply'`` and ``'entries'`` the object is one array whose leading axes are the jet axes. An
    object of the other type than ``kind`` says is not guarded against: a tuple given with ``kind='apply'`` is made
    into one array, which fails where the modes differ in size and otherwise reads the mode axis as a jet axis. The
    entries kind takes ``order = ()`` only (its sample, an integer index, cannot carry jets): any other jet shape
    raises, and with ``()`` the functions of this module return its data as they are.

    Five groups of functions:

    - **The data metric.** :py:func:`data_metric` is ``M: Y* -> Y``, ``gamma * omega**2 * r`` elementwise: what a
      transpose is applied to for the gradient of a weighted fit. Its weight is of the type of ``z`` (each axis 1 or
      ``z``'s size); :py:func:`blocks_to_weight` makes one from a value per block.
    - **The dual jet,** the engine's form of an element of ``Y``. :py:func:`jet_to_dual_jet` makes the engine's seed
      from a residual: the data metric at ``gamma = 1`` (``weight**2``, entry by entry), then the turn, a flip of every
      jet axis.
      :py:func:`dual_jet_to_jet` is its inverse. They are for the engine's ``w_tilde`` and its held tilde variables,
      never for a transpose.
    - **Derivative data.** The library works in Taylor coefficients, everywhere. A user whose data are derivatives
      converts them before fitting: :py:func:`derivatives_to_taylor`, :py:func:`taylor_to_derivatives`,
      :py:func:`derivative_weight_to_taylor_weight`, and :py:func:`prepare_derivative_data`, which does the data, the
      validation data and the weight in one call. The mixed derivative ``d^k / ds^k`` of ``s^k`` is
      ``k_1! ... k_m!``, the factor of slot ``k``. No fitting function, oracle or sampling method has a keyword for
      derivative data.
    - **The input jets.** A sampling function with a jet shape takes input jets, the Taylor coefficients of its input
      vectors as polynomials in the jet variables. :py:func:`affine_jet` makes the input jet of a point moved along
      directions, ``w + s_1 p_1 + ... + s_m p_m`` (the line ``w + s p`` with one), and :py:func:`index_to_one_hot` the
      one-hot vectors of a grid point, the apply kind's sample of an entry.
    - **Checkers.** :py:func:`check_sample`, :py:func:`check_data` and :py:func:`check_weight` raise a ``ValueError``
      that names what is wrong with the form or the shape of a sample, its data or its weight. They are checkers, not
      guarantees: no backend function calls them. A backend function given a wrong shape computes a wrong answer or
      fails deep inside; call the checker first if you want the error. Shapes are static, so every checker also runs
      under ``jax.jit``.

    **The weight** ``omega`` of a fit, like the data ``y``, is of the type of ``z``: each array of the rank of ``z``'s
    array, each axis of size 1 or ``z``'s size (``F``, ``W``, the stack ``C``, the mode edge), never the stack of
    directions ``K``. A size of 1 is the same value along that axis: a weight per slot has size 1 off the jet axes, a
    weight per sample size 1 on them. :py:func:`blocks_to_weight` makes one from a value per block (per mode and slot,
    per slot, or one number), the form older code used. The misfit is ``1/2 sum omega**2 r**2`` over every entry, on Taylor
    coefficient residuals (:py:func:`data_metric`). **With no weight given (``None``) the weight is ones**: weights of 1.0
    in the natural coordinates of the data, the plain sum of squares of the Taylor coefficient residuals.

    **The data coordinates are Taylor coefficients, everywhere.** Data measured as derivatives are converted once, at the
    boundary, data and weight together (:py:func:`prepare_derivative_data`); a weight computed from the data is computed
    after the data are converted (the recipe is in :py:func:`prepare_derivative_data`).

and the walk-through, `jets.py:67-152`, as it is in the file (not re-quoted).

After, the whole docstring (indented four spaces here). **Unchanged byte for byte** (by `difflib` against the tree;
the tree's line numbers): 5-14, 16, 20-26, 28-30, 39-40, 45-50, 54, 62-63, 66-83, 85, 88, 91-92, 94-95, 97-98, 100,
104-106, 108-113, 118-126 (three new lines inserted after 118), 128-129, 131-132, 135-137, 142-145, 147-148, 152-153.
**Changed, and why:** 15, the last sentence of the opening ("the full weight": the block weight is not of the type of
`z`); 17-19, a new paragraph "**The kind is in the name**" before "**``kind`` says ...**", whose first lines lose the
removed pair from the list of the functions that compute (line 19 is left short so that 20-26 stay); 27, "these
functions" for "the functions of this module", which now holds functions that take no kind; 31-38 and 41-44, the
first three of the five groups; 51-53, the checkers' bullet from "guarantees:" on (the batch's `check` calls them,
since part 0; re-filled to its end); 55-61, "**The weight**" replaced by "**The two weights**" and a paragraph on the
batch's one weight; 64-65, the new functions' names; 84-151, each line that called `prepare_derivative_data` or
`blocks_to_weight` or printed its weight, on the new functions, with the words that frame them ("weight" to "block
weight"; "``F + (1,)``, the same for every sample" to "``F``"; the probe paragraph's form of the weight).

    """Jets of the sampling outputs: the dual jet, derivative data, the input jets, and the checkers of a sample, its data
    and its weight.

    A **jet** here is what a sampling function returns with a jet shape ``order = (n_1, ..., n_m)``: the Taylor
    coefficients of its output as a polynomial in the jet variables ``s_1 ... s_m``, on the box ``F = (n_1 + 1, ...,
    n_m + 1)``, the coefficient of ``s_1^k_1 ... s_m^k_m`` at the multi-index ``k`` of ``m`` leading jet axes. With no
    jets, ``order = ()``, there are no jet axes, ``F = ()``. The jet shape is a tuple, always: an integer is not one and
    raises. An object "of the type of ``z``" is one output of a sampling kind: for ``'probe'`` a ``len=d`` tuple or list,
    one array of shape ``F + W + C + (Ni,)`` per mode; for ``'apply'`` one array of shape ``F + W + C``; for
    ``'entries'``, which has no jets, one array of shape ``W + C`` (``C`` the model's stack of base points, ``()`` for an
    unstacked model). The data ``y`` of a fit, the residual ``r = z - y`` and the full weight follow that type.

    **The kind is in the name** of each function of the two weights whose computation, or the check of its arguments,
    depends on it: the data metrics, the dual-jet converters and the preparation of derivative data are ``probe_*`` and
    ``apply_*`` functions (and :py:func:`entries_data_metric`); the other functions that depend on it still take ``kind``
    (below). A ``probe_*`` function takes one array per mode, a tuple or a list, and returns a tuple; a single array (probe
    values packed for the uniform layout) raises a ``TypeError`` naming
    :py:func:`~t3toolbox.backend.ut3_operations.unpack_vectors`, except in :py:func:`probe_data_metric`, which also takes
    one packed array, ``(d,) + F + ... + (N,)``, and returns that form. An ``apply_*`` function takes one array whose
    leading axes are the jet axes. The entries kind has data and no jets: it has a metric and no converter.

    **``kind`` says which type an object is of**, in every function that takes it; the object itself is never
    looked at to decide it. For ``'probe'`` the functions that compute (:py:func:`derivatives_to_taylor`,
    :py:func:`taylor_to_derivatives`,
    :py:func:`prepare_derivative_data`) go over the modes along the first axis of the object and return a tuple, one
    array per mode. So a tuple, a list, and an array packed for the uniform layout, ``(d,) + F + W + ... + (N,)``,
    are all taken mode by mode, and the packed array gives what ``tuple(packed)`` gives (``xnp.stack`` packs the
    result again). For ``'apply'`` and ``'entries'`` the object is one array whose leading axes are the jet axes. An
    object of the other type than ``kind`` says is not guarded against: a tuple given with ``kind='apply'`` is made
    into one array, which fails where the modes differ in size and otherwise reads the mode axis as a jet axis. The
    entries kind takes ``order = ()`` only (its sample, an integer index, cannot carry jets): any other jet shape
    raises, and with ``()`` these functions return its data as they are.

    Five groups of functions:

    - **The data metric** ``M: Y* -> Y``, ``gamma * block_weight**2 * full_weight**2 * r``: what a transpose is applied
      to for the gradient of a weighted fit. :py:func:`probe_data_metric`, :py:func:`apply_data_metric`,
      :py:func:`entries_data_metric`; :py:func:`data_metric` is the metric of the batch's one weight (below).
    - **The dual jet,** the engine's form of an element of ``Y``: the data metric at ``gamma = 1``, then the turn, a
      flip of every jet axis (:py:func:`probe_jet_to_dual_jet`, :py:func:`apply_jet_to_dual_jet`), and its inverse
      (:py:func:`probe_dual_jet_to_jet`, :py:func:`apply_dual_jet_to_jet`). They are for the engine's ``w_tilde`` and
      its held tilde variables, never for a transpose. The entries kind has nothing to turn: its dual jet is
      :py:func:`entries_data_metric` with no scale.
    - **Derivative data.** The library works in Taylor coefficients, everywhere. A user whose data are derivatives
      converts them before fitting: :py:func:`derivatives_to_taylor`, :py:func:`taylor_to_derivatives`,
      :py:func:`derivative_block_weight_to_taylor`, and :py:func:`prepare_probe_derivative_data` /
      :py:func:`prepare_apply_derivative_data`, which do the data, the validation data and the block weight in one
      call. The mixed derivative ``d^k / ds^k`` of ``s^k`` is ``k_1! ... k_m!``, the factor of slot ``k``. No fitting
      function, oracle or sampling method has a keyword for derivative data.
    - **The input jets.** A sampling function with a jet shape takes input jets, the Taylor coefficients of its input
      vectors as polynomials in the jet variables. :py:func:`affine_jet` makes the input jet of a point moved along
      directions, ``w + s_1 p_1 + ... + s_m p_m`` (the line ``w + s p`` with one), and :py:func:`index_to_one_hot` the
      one-hot vectors of a grid point, the apply kind's sample of an entry.
    - **Checkers.** :py:func:`check_sample`, :py:func:`check_data` and :py:func:`check_weight` raise a ``ValueError``
      that names what is wrong with the form or the shape of a sample, its data or its weight. They are checkers, not
      guarantees: no backend function calls them but :py:meth:`~t3toolbox.backend.fitting.LeastSquaresBatch.check`,
      itself a checker. A backend function given a wrong shape computes a wrong answer or fails deep inside; call the
      checker first if you want the error. Shapes are static, so every checker also runs under ``jax.jit``.

    **The two weights.** The measurement space is a direct sum of **blocks**: one per mode and jet slot (probe), one per
    slot (apply), one in all (entries). The data metric weighs it with two weights, which multiply,
    ``M = gamma * block_weight**2 * full_weight**2``:

    - the **block weight**, one number per block, of the block shape exactly: ``(d,) + F`` (probe), ``F`` (apply),
      ``()`` (entries). It is the same array on both layouts, and it sits on the leading axes of what it weighs (the mode
      and the jet axes), whatever follows them. An equalizing weight, a noise level per mode, a weight per slot and the
      ``k!`` of derivative data are block weights.
    - the **full weight**, one number per measured number, of ``z``'s shape, where an axis of the stacks ``W`` (the
      samples) or ``C`` (the base points) may be 1, meaning the same for every sample, or for every model of a stack. A
      weight per coordinate of a mode, the same for every sample, is ``F + (1,)*len(W) + (1,)*len(C) + (N_i,)``.

    A size of 1 is allowed on the stack axes only: the mode, the jet slots and the mode edge are the parts of one
    measurement, and a size of 1 there is refused. The data ``y`` are exactly ``z``'s shape, but for ``C`` axes of 1
    (data shared by a stack). **With no weight (``None``) every factor is one**: weights of 1.0 in the natural coordinates
    of the data, the plain sum of squares of the Taylor coefficient residuals. The two multiply: a relative full weight
    computed on the Taylor data, ``1 / abs(y_taylor)``, passed beside the ``k!`` table that
    :py:func:`prepare_apply_derivative_data` returns for no weight, weighs slot ``k`` by ``k_1! ... k_m!`` more than the
    relative misfit; computed on the derivative data, ``1 / abs(y_derivatives)``, it gives the derivatives' relative misfit
    exactly.

    **The batch's one weight.** A :py:class:`~t3toolbox.backend.fitting.LeastSquaresBatch` carries one weight, of the type
    of ``z`` with each axis 1 or ``z``'s size, which the oracle passes to the engine as the full weight (so a size-1 mode,
    jet or edge axis is refused there). The functions of that weight are :py:func:`data_metric` (its metric,
    ``gamma * weight**2 * r`` elementwise, with no ``kind``) and, taking ``kind``, :py:func:`blocks_to_weight` (a weight
    from one value per block), :py:func:`derivative_weight_to_taylor_weight`, :py:func:`prepare_derivative_data` and
    :py:func:`check_weight`. **Until the batch takes the two weights, a block weight reaches a fit only as that one
    weight**: placed by :py:func:`blocks_to_weight` for the apply and entries kinds, and written out to ``z``'s shape for
    probe (``blocks_to_weight``'s probe weight has an edge of 1, which the engine refuses).

    **The data coordinates are Taylor coefficients, everywhere.** Data measured as derivatives are converted once, at the
    boundary, data and block weight together (:py:func:`prepare_probe_derivative_data`,
    :py:func:`prepare_apply_derivative_data`); a weight computed from the data is computed after the data are converted
    (the recipe is in :py:func:`prepare_probe_derivative_data`).

    Examples
    --------
    Derivative data. The example uses the apply kind with one jet variable, whose data have the shape ``F + W``.

    >>> import numpy as np
    >>> import t3toolbox.backend.jets as jets
    >>> order = (3,)

    The derivatives of ``1 / (1 - s)`` at ``s = 0`` are ``0!, 1!, 2!, 3!``. Its Taylor coefficients are all 1.

    >>> y_derivatives = np.array([[1.0], [1.0], [2.0], [6.0]])              # shape F + W, with W = (1,)
    >>> print(jets.derivatives_to_taylor('apply', order, y_derivatives)[:, 0].tolist())
    [1.0, 1.0, 1.0, 1.0]
    >>> y_back = jets.taylor_to_derivatives('apply', order, jets.derivatives_to_taylor('apply', order, y_derivatives))
    >>> print(y_back[:, 0].tolist())
    [1.0, 1.0, 2.0, 6.0]

    Case 1. Taylor data. Nothing to do: the fit uses the data and the weights as given, and no weight means ones.

    Case 2. Derivative data and a block weight chosen for derivatives, here one per slot (``F``). One call prepares
    both:

    >>> block_derivatives = np.array([1.0, 10.0, 10.0, 10.0])
    >>> y, block, _ = jets.prepare_apply_derivative_data(order, y_derivatives, block_derivatives)
    >>> print(y[:, 0].tolist())
    [1.0, 1.0, 1.0, 1.0]
    >>> print(block.tolist())
    [1.0, 10.0, 20.0, 60.0]

    The data are divided by ``t!`` and the block weight is multiplied by it: a weight goes the opposite way.

    Case 3. Derivative data and NO weight. The trap: ones on the DERIVATIVES are not ones on the Taylor
    coefficients. The same call returns the block weight ``t!``, which you then pass to the fit:

    >>> y, block, _ = jets.prepare_apply_derivative_data(order, y_derivatives)
    >>> print(block.shape, block.tolist())
    (4,) [1.0, 1.0, 2.0, 6.0]

    Validation data given to the same call are converted like the data:

    >>> _, _, validation = jets.prepare_apply_derivative_data(order, y_derivatives, validation=2.0 * y_derivatives)
    >>> print(validation[:, 0].tolist())
    [2.0, 2.0, 2.0, 2.0]

    In every case the objective is the one you wrote down. For a model whose Taylor coefficients are ``z``:

    >>> z = np.array([[1.0], [0.9], [1.2], [0.8]])
    >>> objective = lambda block, prediction, data: 0.5 * float(np.sum((block[:, None] * (prediction - data)) ** 2))
    >>> in_derivatives = objective(block_derivatives, jets.taylor_to_derivatives('apply', order, z), y_derivatives)
    >>> y, block, _ = jets.prepare_apply_derivative_data(order, y_derivatives, block_derivatives)
    >>> print(bool(np.isclose(in_derivatives, objective(block, z, y))))
    True

    A full weight is not converted: a full weight chosen for the derivative residuals is passed as it is, since the
    factorials are constant on a block and the block weight returned carries them.

    Derivative data passed to a fit unconverted are read as Taylor coefficients, which is a different problem: the
    order-3 target would be 6 where it should be 1. The library cannot detect this.

    In two jet variables, at the jet shape ``(1, 2)``, slot ``(k_1, k_2)`` is divided by ``k_1! k_2!``: the mixed
    derivative of ``s_1^k_1 s_2^k_2``. With no weight, every slot gets that factor:

    >>> y_derivatives = np.ones((2, 3, 5))                                  # apply: F + W = (2, 3) + (5,)
    >>> y, block, _ = jets.prepare_apply_derivative_data((1, 2), y_derivatives)
    >>> print(y[:, :, 0].tolist())
    [[1.0, 1.0, 0.5], [1.0, 1.0, 0.5]]
    >>> print(block.tolist())
    [[1.0, 1.0, 2.0], [1.0, 1.0, 2.0]]

    The probe kind has one array per mode, ``F + W + (Ni,)``, and a block weight ``(d,) + F``, one number per mode and
    slot. With no weight the block weight returned is the factorials in every mode:

    >>> np.random.seed(0)
    >>> y_derivatives = [np.random.randn(4, 5, N) for N in (6, 7)]          # d = 2 modes, F = (4,), W = (5,)
    >>> y, block, _ = jets.prepare_probe_derivative_data((3,), y_derivatives)
    >>> print([y_i.shape for y_i in y], block.shape)
    [(4, 5, 6), (4, 5, 7)] (2, 4)
    >>> print(block.tolist())
    [[1.0, 1.0, 2.0, 6.0], [1.0, 1.0, 2.0, 6.0]]
    >>> print(bool(np.allclose(y[1][3], y_derivatives[1][3] / 6.0)))        # mode 1, slot 3: divided by 3!
    True

    A block weight per mode and slot, chosen for derivatives, is converted slot by slot:

    >>> blocks = np.array([[1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0]])
    >>> _, block, _ = jets.prepare_probe_derivative_data((3,), y_derivatives, blocks)
    >>> print(block.tolist())
    [[1.0, 1.0, 2.0, 6.0], [2.0, 2.0, 4.0, 12.0]]
    """

**What I changed in the fourth implementer's draft, and why:**
- "The functions that still take ``kind`` (:py:func:`derivatives_to_taylor`, :py:func:`taylor_to_derivatives`, the
  checkers) ..." listed as all of them a set that misses `blocks_to_weight`, `derivative_weight_to_taylor_weight` and
  `prepare_derivative_data`, which take `kind` until part 5; and it dropped today's true and useful sentences on how
  they read a probe object (along the first axis, a packed array as `tuple(packed)`; an object of the other type not
  guarded against). I kept today's paragraph, minus the removed pair, and put the new rule in its own paragraph before
  it.
- "the metrics, the dual jet and the derivative data are ``probe_*``, ``apply_*``": `derivative_block_weight_to_taylor`
  has no kind in its name, and `derivatives_to_taylor` / `taylor_to_derivatives` keep `kind` until K6; now "the
  preparation of derivative data". The single-array refusal (a `TypeError` naming `unpack_vectors`) is said once here.
- The checkers: the draft dropped `check_weight` (it stays until part 4) and "call the checker first if you want the
  error"; both kept. "no backend function calls them" was untrue since part 0 (the batch's `check` calls them); fixed
  ("but ... `LeastSquaresBatch.check`, itself a checker", as `tests/test_jets.py::TestCheckers::
  test_no_backend_module_calls_a_checker` pins it).
- "A fit weighs it with two weights": untrue on part 3's tree, where the batch still has one weight; now "The data
  metric weighs it". The batch's one weight gets its own paragraph, true of parts 3 and 4's interval: it names the five
  functions of that form without calling them removed (part 5 deletes the paragraph with them; added to §5 below).
- The caution about the two weights multiplying was stated so that it could be read either way; now it says what
  happens, with the plan's §2.2 condition (round 1, finding 1: my first version lost it): a relative full weight
  computed on the Taylor data and passed beside the `k!` table weighs slot `k` by `k!` more than the relative misfit;
  computed on the derivative data it gives the derivatives' relative misfit exactly (`part3_check_math.py` check 7b).
  "A full weight is the same in both coordinates" (four places) became "a full weight chosen for the derivative
  residuals is passed as it is".
- Round 1, finding 2 (the orchestrator's ruling): the texts that tell the reader to pass a block weight "to the fit"
  are kept as the slice's final text, and the paragraph on the batch's one weight gains one marked transitional
  sentence (in bold) saying how a block weight reaches a fit on this tree; part 4 deletes it (§7).
- Round 1, finding 3: "**The kind is in the name**" is scoped to the functions of the two weights; the functions that
  still take ``kind`` are named by the next paragraph.
- "**The data coordinates ...**" and the walk-through point to the new names; the draft's "(validation data, as
  today, ...)" and "(two jet variables as today, ...)" are written out.
- The probe example keeps today's check that slot 3 is divided by `3!` and its `blocks` variable (the draft dropped the
  first and inlined the second).

### 2.2 The three metrics (new; their source is `data_metric`, `jets.py:616-801`)

The headers (note §4.4 with the `typ.Any` rule: `PerSite` is K2's, so the probe metric's `r`, full weight and return,
each a per-mode object in two forms, a tuple or a list or one packed array, stay `typ.Any` until K2 adds the `TypeVar`;
every other annotation is precise). Names and types aligned across each signature; the comment column per
blank-delimited group (`docs/contributor/signature_style.md`): the scale, whose type is twice as long as the others, is
its own group, and for entries the block weight joins it.

```python
def probe_data_metric(
        order:            typ.Tuple[int, ...],      # the jet shape; F = tuple(n+1 for n in order)
        r:                typ.Any,                  # Y*: len=d, elm_shape=F+W+[K]+C+(Ni,); or packed
                                                    #   (d,)+F+W+[K]+C+(N,)
        block_weight:     typ.Optional[NDArray],    # shape=(d,)+F exactly; None = ones
        full_weight:      typ.Optional[typ.Any],    # in r's form and rank: the mode, F and the edge exact, each
                                                    #   other axis 1 or r's size; None = ones

        minibatch_scale:  typ.Optional[typ.Union[float, NDArray]],   # gamma: a number or a 0-d array; None = 1
) -> typ.Any:                                       # M r: Y, in r's form

def apply_data_metric(
        order:            typ.Tuple[int, ...],      # the jet shape; F = tuple(n+1 for n in order)
        r:                NDArray,                  # Y*: shape=F+W+[K]+C
        block_weight:     typ.Optional[NDArray],    # shape=F exactly; None = ones
        full_weight:      typ.Optional[NDArray],    # r's rank, F exact, each other axis 1 or r's size; None = ones

        minibatch_scale:  typ.Optional[typ.Union[float, NDArray]],   # gamma: a number or a 0-d array; None = 1
) -> NDArray:                                       # M r: Y, r's shape

def entries_data_metric(
        r:                NDArray,                  # Y*: shape=W+[K]+C

        block_weight:     typ.Optional[typ.Union[NDArray, float]],   # shape=() exactly (a number); None = 1
        full_weight:      typ.Optional[NDArray],                     # r's rank, each axis 1 or r's size; None = ones
        minibatch_scale:  typ.Optional[typ.Union[float, NDArray]],   # gamma: a number or a 0-d array; None = 1
) -> NDArray:                                       # M r: Y, r's shape
```

**`probe_data_metric`:**

    """The data metric ``M: Y* -> Y`` of the probe kind: ``gamma * block_weight**2 * full_weight**2 * r``.

    The misfit of a least-squares fit is ``f = 1/2 <M r, r>`` with ``r = z - y``, and its gradient is ``J^T (M r)``.
    ``r`` is a measurement, of the type of ``z`` (an element of ``Y*``); ``M r`` is an element of ``Y``, the space the
    transposes take, paired with ``z`` slot by slot. So the gradient of a weighted fit is a transpose applied to this
    function's result, ``t3_probe_corewise_transpose(x, ww, probe_data_metric(order, r, b, f, gamma), order)``; a
    transpose applies no weight of its own.

    **The two weights** (the module docstring): ``block_weight``, one number per mode and slot, of shape ``(d,) + F``
    exactly, sits on the leading axes of ``r`` (row ``i`` on the jet axes of mode ``i``); ``full_weight``, in ``r``'s
    form and of ``r``'s rank, has the mode, the jet axes and the edge exact (``d`` arrays, or a packed first axis of
    ``d``; ``F``; the last axis) and each axis between them 1 or ``r``'s size. ``minibatch_scale`` is the scale
    ``gamma`` of a drawn batch, the number of samples of the full batch over the number drawn. All three are
    required: ``None`` written out means ones, or a scale of 1.

    **Its forms.** ``r`` is a tuple or a list of ``d`` arrays (one per mode), ``F + W + [K] + C + (N_i,)``, or one array
    packed for the uniform layout, ``(d,) + F + W + [K] + C + (N,)``; the full weight is in the same form, and so is
    the result (a tuple for a tuple or a list). The function is told nothing of the axes between ``F`` and the edge,
    so a stack of directions ``K`` after ``W`` needs nothing for the block weight, and a full weight has an axis of 1
    for it. It holds no masks: with zero padding in a packed ``r`` and finite padding in its full weight, the result's
    padding is zero.

    **What raises** (structural, so also under ``jax.jit``): a jet shape that is not a tuple of nonnegative integers (a
    ``TypeError``; a negative entry, a ``ValueError``); an ``r`` with no mode, or an array of ``r`` that does not lead
    with ``F`` exactly and then have an edge (packed: the mode axis, ``F``, the edge), since the block weight would
    broadcast a size-1 slot axis of ``r``; a block weight of another shape than ``(d,) + F``; a full weight of another
    rank than ``r``'s, with the mode, a jet axis or the edge other than ``r``'s, or an axis between them neither 1 nor
    ``r``'s size; a scale that is not one number. A ``TypeError`` for a container of the wrong kind: a block weight
    given as a tuple or a list, or a full weight in the other form than ``r``'s.

    **Coordinates.** Data are Taylor coefficients, everywhere: data given as derivatives are converted once, with their
    block weight, by :py:func:`prepare_probe_derivative_data`. A weight computed from the data is computed after the
    conversion, on the Taylor data, for instance ``equalizing_weight(data_block_norms('probe', order, y))``, a block
    weight, passed as it is.

    **The dtype**, of each array of the result, is the lowest floating precision of ``r``'s array and the weights
    given (the default float when none is floating; on jax, no more than jax's own float); the scale is cast to it and
    does not raise it. The result is on jax if any input is. The other metrics and the dual-jet converters of this
    module follow the same rule.

    Examples
    --------
    One value per mode and slot; mode 1, slot 2 weighs 3, so its metric is 9 times ``r`` there:

    >>> import numpy as np
    >>> import t3toolbox.backend.jets as jets
    >>> rng = np.random.default_rng(0)
    >>> r = [rng.standard_normal((3, 4, N)) for N in (5, 6)]          # d = 2, F + W + (Ni,), F = (3,), W = (4,)
    >>> block = np.array([[1.0, 1.0, 1.0], [1.0, 2.0, 3.0]])          # (d,) + F
    >>> c = jets.probe_data_metric((2,), r, block, None, None)
    >>> print(type(c).__name__, bool(np.allclose(c[1][2], 9.0 * r[1][2])))
    tuple True

    The trap of a metric that does not know the kind, refused: a weight per slot, ``(n+1,)``, against a probe ``r``
    with ``d = n+1`` modes would be read per mode.

    >>> r1 = [rng.standard_normal((2, 4, N)) for N in (5, 6)]         # order (1,): F = (2,), and d = 2
    >>> jets.probe_data_metric((1,), r1, np.array([1.0, 2.0]), None, None)   # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: probe_data_metric: the block weight has shape (2,) ...

    The packed form, its full weight packed too. The mode axis is exact: a full weight with a mode axis of 1 would weigh
    every mode with mode 0's numbers.

    >>> from t3toolbox.backend.ut3_operations import pack_vectors
    >>> packed = pack_vectors(r)                                      # (d,) + F + W + (N,), N = 6, zero padding
    >>> full = 0.5 + rng.random((2, 3, 1, 6))                         # the mode, F and the edge exact; W of 1
    >>> print(jets.probe_data_metric((2,), packed, block, full, None).shape)
    (2, 3, 4, 6)
    >>> jets.probe_data_metric((2,), packed, block, full[:1], None)  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: probe_data_metric: the full weight has shape (1, 3, 1, 6) ...
    """

**`apply_data_metric`:**

    """The data metric ``M: Y* -> Y`` of the apply kind: ``gamma * block_weight**2 * full_weight**2 * r``.

    As :py:func:`probe_data_metric`, for the apply kind's ``r``: one array ``F + W + [K] + C`` (one number per sample
    and slot); the block weight one number per slot, of shape ``F`` exactly, on the leading axes; the full weight of
    ``r``'s rank, ``F`` exact and each other axis 1 or ``r``'s size. The block weight, the full weight and
    ``minibatch_scale`` are all required (``None`` written out). The gradient of a weighted fit is a transpose applied
    to the result, ``t3_apply_corewise_transpose(x, ww, apply_data_metric(order, r, b, f, gamma), order)``.

    **What raises** (structural, also under ``jax.jit``): a jet shape that is not a tuple of nonnegative integers; an
    ``r`` whose leading axes are not ``F`` exactly; a block weight of another shape than ``F``; a full weight of
    another rank than ``r``'s, with a jet axis other than ``r``'s, or another axis neither 1 nor ``r``'s size; a
    scale that is not one number. A ``TypeError`` for an ``r``, a block weight or a full weight given as a tuple or a
    list. The dtype is :py:func:`probe_data_metric`'s.

    Examples
    --------
    The gradient of a weighted fit, a full weight per sample: a transpose applied to the result.

    >>> import numpy as np
    >>> import t3toolbox.backend.jets as jets
    >>> import t3toolbox.backend.apply as apply
    >>> from t3toolbox.backend.t3_constructors import t3_corewise_randn
    >>> np.random.seed(0)
    >>> x = t3_corewise_randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> ww = [np.random.randn(7, N) for N in (4, 5, 6)]                # W = (7,), no jets
    >>> y = np.random.randn(7)
    >>> weight = np.random.rand(7)                                      # one full weight per sample
    >>> r = apply.t3_apply(x, ww) - y
    >>> g = apply.t3_apply_corewise_transpose(x, ww, jets.apply_data_metric((), r, None, weight, None))
    >>> dx = t3_corewise_randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> f = lambda t: 0.5 * float(np.sum(weight**2 * (apply.t3_apply((tuple(a + t * b for a, b in zip(x[0], dx[0])),
    ...                                                                  tuple(a + t * b for a, b in zip(x[1], dx[1]))),
    ...                                                                 ww) - y)**2))
    >>> slope = sum(float(np.sum(gi * di)) for gs, ds in zip(g, dx) for gi, di in zip(gs, ds))
    >>> print(bool(np.isclose(slope, (f(1e-6) - f(-1e-6)) / 2e-6, rtol=1e-6)))
    True

    A block weight per slot multiplies its slot's data by its square; a zero leaves the slot out of the fit:

    >>> r3 = np.random.randn(3, 7)                                      # order (2,): F + W = (3,) + (7,)
    >>> c = jets.apply_data_metric((2,), r3, np.array([1.0, 2.0, 0.0]), None, None)
    >>> print(bool(np.allclose(c, [r3[0], 4.0 * r3[1], 0.0 * r3[2]])))
    True
    """

**`entries_data_metric`:**

    """The data metric ``M: Y* -> Y`` of the entries kind, which has data and no jets: :py:func:`apply_data_metric`
    at ``order = ()``, with its own name in its messages. ``r`` is one number per grid point, ``W + [K] + C``; the
    block weight one number (the entries kind has one block, all of its data), a scalar or a 0-d array; the full
    weight of ``r``'s rank, each axis 1 or ``r``'s size; ``minibatch_scale`` the scale ``gamma``. All three are
    required (``None`` written out). What raises and the dtype are :py:func:`apply_data_metric`'s.

    >>> import numpy as np
    >>> import t3toolbox.backend.jets as jets
    >>> r = np.array([1.0, 2.0, 0.5])                                   # W = (3,)
    >>> print(jets.entries_data_metric(r, 2.0, np.array([1.0, 0.0, 1.0]), None).tolist())   # 4 * full**2 * r
    [4.0, 0.0, 2.0]
    """

**What the metrics check** (structural, before `_metric`; note §4.4's table exactly): `order` by
`contractions._read_order` (probe, apply); `r` (probe) a tuple or a list of `d >= 1` arrays, each of rank `>= m + 1`
leading with `F` exactly, or one array of rank `>= m + 2` with `d = shape[0]` and then `F` exactly; `r` (apply) one
array of rank `>= m` leading with `F`; (entries) one array; the block weight `np.shape == (d,) + F`, `F`, `()`, never a
tuple or a list; the full weight in `r`'s form, per array `r`'s rank, the mode (packed: axis 0), `F` and (probe) the
edge exact, each other axis 1 or `r`'s size; the scale 0-d. **A container of the wrong kind is a `TypeError`** (an `r`
or a weight of apply or entries given as a tuple or a list; a probe full weight in the other form than `r`'s; a block
weight as a tuple or a list), a shape a `ValueError` (decision P3-3 of the note: the note's §4 "`TypeError` for a wrong
type", applied to every container; the engine's own `ValueError` for a tuple `y` of apply is part 2's and unchanged).

**What I changed in the fourth implementer's draft, and why:**
- The signatures are aligned in the house form (the draft left that to the build, which the slice's rule does not
  allow), with the probe metric's full weight comment made exact ("in r's form and rank").
- "What raises" made exact: the jet shape's `TypeError` and `ValueError`; an array of a ragged `r` too short for `F`
  and the edge; the `TypeError`s of the wrong containers (the draft named one); the order of the clauses as the checks
  run.
- "it takes zero padding in" said what happens to the full weight's padding too: the result's padding is zero when
  `r`'s padding is zero and the full weight's is finite (a full weight packed by `pack_vectors` has zero padding).
- The dtype rule is stated once, in `probe_data_metric`, for each array of the result (the ragged metric forms each
  mode's array alone, so mixed-precision modes keep their own), with the default float for integer data, which the
  draft omitted; it names the other metrics and the converters as following it.
- The packed example's comment "(the M arc's kind-free metric broadcast it over the modes)" is history in a public
  docstring; now it says what a mode axis of 1 would do.
- `entries_data_metric`'s example printed `-0.0` (a zero weight times a negative residual); `r` is now nonnegative,
  so the output teaches "a zero deletes the sample" without a signed zero.
- `apply_data_metric`'s block example says that a zero block leaves the slot out (its third slot is zero).

### 2.3 The dual-jet converters (new; their source is `jet_to_dual_jet` and `dual_jet_to_jet`, `jets.py:324-541`)

The pair `jet_to_dual_jet`, `dual_jet_to_jet` is removed in part 3 (no library caller: `k1_sites.py`; a grep of
`t3toolbox/`, `docs/` and `examples/` finds the pair in `jets.py` only, 2.6), with its `__all__` entries; `_mode_weights` stays (`prepare_derivative_data` reads through it), `_omega_squared`
goes (2.0). The headers (note §4.5; ragged only, so no `typ.Any`: the jet is `typ.Sequence[NDArray]`; the probe full
weight, twice as long a type, is its own group):

```python
def probe_jet_to_dual_jet(
        order:         typ.Tuple[int, ...],     # the jet shape; F = tuple(n+1 for n in order)
        jet:           typ.Sequence[NDArray],   # Y*: len=d, elm_shape=F+W+[K]+C+(Ni,)
        block_weight:  typ.Optional[NDArray],   # shape=(d,)+F exactly; None = ones

        full_weight:   typ.Optional[typ.Sequence[NDArray]],    # len=d, as probe_data_metric's; None = ones
) -> typ.Tuple[NDArray, ...]:                   # Y, turned: the metric at gamma = 1, every jet axis flipped;
                                                #   len=d, elm_shape=F+W+[K]+C+(Ni,)

def apply_jet_to_dual_jet(
        order:         typ.Tuple[int, ...],     # the jet shape; F = tuple(n+1 for n in order)
        jet:           NDArray,                 # Y*: shape=F+W+[K]+C
        block_weight:  typ.Optional[NDArray],   # shape=F exactly; None = ones
        full_weight:   typ.Optional[NDArray],   # as apply_data_metric's; None = ones
) -> NDArray:                                   # Y, turned: the metric at gamma = 1, every jet axis flipped;
                                                #   the jet's shape

def probe_dual_jet_to_jet(
        order:         typ.Tuple[int, ...],     # the jet shape; F = tuple(n+1 for n in order)
        dual_jet:      typ.Sequence[NDArray],   # Y, turned: len=d, elm_shape=F+W+[K]+C+(Ni,)
        block_weight:  typ.Optional[NDArray],   # shape=(d,)+F exactly; None = ones

        full_weight:   typ.Optional[typ.Sequence[NDArray]],    # len=d, as probe_data_metric's; None = ones
) -> typ.Tuple[NDArray, ...]:                   # Y*: every jet axis flipped back, divided by
                                                #   block_weight**2 * full_weight**2; len=d

def apply_dual_jet_to_jet(
        order:         typ.Tuple[int, ...],     # the jet shape; F = tuple(n+1 for n in order)
        dual_jet:      NDArray,                 # Y, turned: shape=F+W+[K]+C
        block_weight:  typ.Optional[NDArray],   # shape=F exactly; None = ones
        full_weight:   typ.Optional[NDArray],   # as apply_data_metric's; None = ones
) -> NDArray:                                   # Y*: every jet axis flipped back, divided by
                                                #   block_weight**2 * full_weight**2; the dual jet's shape
```

**`probe_jet_to_dual_jet`:**

    """Make a probe jet into a dual jet: the data metric at ``gamma = 1``, then the turn, a flip of every jet axis.

    **Its type is** ``Y* -> Y`` **in the engine's turned coordinates**: ``flip(probe_data_metric(order, jet, b, f,
    None))``, mode by mode. With no weights it reads as the turn alone, ``Y -> Y`` turned: an element of ``Y`` in slot
    coordinates (what :py:func:`probe_data_metric` returns) into the engine's form. **It is for**
    :py:func:`~t3toolbox.backend.sampling_variables.sampling_variables`' ``w_tilde`` **and its held tilde variables,
    never for a transpose**: a transpose takes an element of ``Y`` in slot coordinates, unturned, and turns it itself.

    A residual ``r`` is a jet, in forward order. The engine's adjoint sweeps are seeded by a dual jet, the functional
    ``a -> sum_k M[k] * r[k] * a[k]`` on jets, ``M = block_weight**2 * full_weight**2`` (``k`` a multi-index of the box
    ``F``, the sum also over the samples and the mode edge). It is stored turned,

        ``dual_jet[k] = M[order - k] * jet[order - k]``,

    so that its pairing with a jet ``a`` is the coefficient of the corner ``s_1^n_1 ... s_m^n_m`` of the product of
    the two as polynomials in ``s``: ``sum_k dual_jet[order - k] * a[k]``. The box keeps this property, which a
    truncation by total degree would not. The weights are applied before the turn: slot ``k`` of the dual jet carries
    the weights of slot ``order - k``.

    **The jet is one array per mode**, a tuple or a list of ``d``, and the result is a tuple. A single array (a jet
    packed for the uniform layout) raises a ``TypeError`` naming
    :py:func:`~t3toolbox.backend.ut3_operations.unpack_vectors`: the converters work on the ragged form, and packing
    comes last. **The weights** are :py:func:`probe_data_metric`'s and are checked as it checks them: the block
    weight of shape ``(d,) + F`` exactly, row ``i`` on the jet axes of mode ``i``; the full weight a tuple or a list of
    ``d`` arrays, each of its mode's rank, ``F`` and the edge exact and each axis between them 1 or the jet's size. So
    a jet with a stack of directions ``K`` takes the block weight as it is and a full weight with an axis of 1 for
    ``K``. The dtype is :py:func:`probe_data_metric`'s.

    Parameters
    ----------
    order: tuple of int
        The jet shape. ``()`` for no jets: nothing is turned, and the dual jet is the metric.
    jet: tuple or list of NDArray
        ``len=d``, ``elm_shape=F+W+[K]+C+(Ni,)``.
    block_weight: NDArray or None
        ``shape=(d,)+F``, one number per mode and slot. ``None`` is ones. Required: pass ``None`` for none.
    full_weight: tuple or list of NDArray, or None
        ``len=d``, each of its mode's rank, ``F`` and the edge exact, each other axis 1 or the jet's size. ``None`` is
        ones. Required: pass ``None`` for none.

    Returns
    -------
    tuple of NDArray
        The dual jet, one array per mode, with the shapes of ``jet``.

    Raises
    ------
    TypeError
        If ``order`` is not a tuple of integers, ``jet`` is a single array, the block weight is a tuple or a list, or
        the full weight is a single array.
    ValueError
        If a jet shape entry is negative, ``jet`` has no mode or an array that does not lead with ``F``, the block
        weight is not of shape ``(d,) + F``, or the full weight has another count of arrays or an array of another
        rank, another jet axis or edge, or an axis neither 1 nor the jet's size.

    See Also
    --------
    probe_dual_jet_to_jet
    apply_jet_to_dual_jet
    probe_data_metric

    Examples
    --------
    One number per mode and slot; mode 1, slot 2 weighs 3, and the turn puts it at slot 0:

    >>> import numpy as np
    >>> import t3toolbox.backend.jets as jets
    >>> np.random.seed(0)
    >>> r = [np.random.randn(3, 4, N) for N in (5, 6)]                  # d = 2, F = (3,), W = (4,)
    >>> block = np.array([[1.0, 1.0, 1.0], [1.0, 2.0, 3.0]])            # (d,) + F
    >>> dual = jets.probe_jet_to_dual_jet((2,), r, block, None)
    >>> print(type(dual).__name__, [dual_i.shape for dual_i in dual])
    tuple [(3, 4, 5), (3, 4, 6)]
    >>> print(bool(np.allclose(dual[1][0], 9.0 * r[1][2])))            # mode 1: slot 0 holds slot 2, weight 3
    True

    The pairing with a jet ``a`` is the corner coefficient of the product, and equals the weighted inner product:

    >>> a = [np.random.randn(3, 4, N) for N in (5, 6)]
    >>> corner = sum(np.sum(dual[i][2 - t] * a[i][t]) for i in range(2) for t in range(3))
    >>> weighted = sum(np.sum(block[i, t] ** 2 * r[i][t] * a[i][t]) for i in range(2) for t in range(3))
    >>> print(bool(np.isclose(corner, weighted)))
    True

    A jet packed for the uniform layout is refused (unpack it first):

    >>> from t3toolbox.backend.ut3_operations import pack_vectors
    >>> jets.probe_jet_to_dual_jet((2,), pack_vectors(r), block, None)   # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    TypeError: probe_jet_to_dual_jet: ... unpack_vectors ...
    """

**`apply_jet_to_dual_jet`:**

    """Make an apply jet into a dual jet: the data metric at ``gamma = 1``, then the turn, a flip of every jet axis.

    As :py:func:`probe_jet_to_dual_jet`, for the apply kind's jet: one array ``F + W + [K] + C``, its leading axes the
    jet axes, ``dual_jet[k] = block_weight[order - k]**2 * full_weight[order - k]**2 * jet[order - k]``. The weights
    are :py:func:`apply_data_metric`'s, checked as it checks them: the block weight of shape ``F`` exactly; the full
    weight of the jet's rank, ``F`` exact and each other axis 1 or the jet's size (an axis of 1 for a stack of
    directions ``K``). A ``TypeError`` for a jet or a weight given as a tuple or a list. The entries kind has no jets,
    so nothing to turn: its dual jet is :py:func:`entries_data_metric` with no scale.

    Parameters
    ----------
    order: tuple of int
        The jet shape. ``()`` for no jets: nothing is turned, and the dual jet is the metric.
    jet: NDArray
        ``shape=F+W+[K]+C``.
    block_weight: NDArray or None
        ``shape=F``, one number per slot. ``None`` is ones. Required: pass ``None`` for none.
    full_weight: NDArray or None
        The jet's rank, ``F`` exact, each other axis 1 or the jet's size. ``None`` is ones. Required: pass ``None``
        for none.

    Returns
    -------
    NDArray
        The dual jet, with the shape of ``jet``.

    Raises
    ------
    TypeError
        If ``order`` is not a tuple of integers, or the jet or a weight is a tuple or a list.
    ValueError
        If a jet shape entry is negative, the jet does not lead with ``F``, the block weight is not of shape ``F``, or
        the full weight has another rank or another jet axis, or an axis neither 1 nor the jet's size.

    See Also
    --------
    apply_dual_jet_to_jet
    probe_jet_to_dual_jet
    apply_data_metric

    Examples
    --------
    One sample at the jet shape ``(2,)``, so the jet has shape ``F + W = (3, 1)``, with one number per slot:

    >>> import numpy as np
    >>> import t3toolbox.backend.jets as jets
    >>> r = np.array([[1.0], [2.0], [3.0]])
    >>> block = np.array([1.0, 2.0, 10.0])                                # F
    >>> dual = jets.apply_jet_to_dual_jet((2,), r, block, None)
    >>> print(dual[:, 0].tolist())                                      # block**2 * r is (1, 8, 300); then turned
    [300.0, 8.0, 1.0]

    The pairing with a jet ``a`` is the corner coefficient of the product, and equals the weighted inner product:

    >>> a = np.array([[0.5], [-1.0], [2.0]])
    >>> corner = sum(dual[2 - t] * a[t] for t in range(3))
    >>> print(bool(np.allclose(corner, np.sum(block[:, None] ** 2 * r * a, axis=0))))
    True

    In two jet variables the turn flips both jet axes, and the pairing is the corner ``s_1^1 s_2^2`` of the product,
    a sum over the slots ``k`` of the box; here a full weight, one number per entry:

    >>> np.random.seed(0)
    >>> r, a, full = np.random.randn(2, 3, 4), np.random.randn(2, 3, 4), 0.5 + np.random.rand(2, 3, 4)
    >>> dual = jets.apply_jet_to_dual_jet((1, 2), r, None, full)            # F + W = (2, 3) + (4,)
    >>> print(bool(np.allclose(dual[0, 0], full[1, 2] ** 2 * r[1, 2])))    # slot (0, 0) holds the corner
    True
    >>> corner = sum(dual[1 - k1, 2 - k2] * a[k1, k2] for k1 in range(2) for k2 in range(3))
    >>> print(bool(np.allclose(corner, np.sum(full ** 2 * r * a, axis=(0, 1)))))
    True
    """

**`probe_dual_jet_to_jet`:**

    """Make a probe dual jet into a jet: the inverse of :py:func:`probe_jet_to_dual_jet`.

    **Its type is** ``Y -> Y*`` **from the engine's turned coordinates**, the inverse of the data metric at
    ``gamma = 1`` after the turn back; with no weights it is the turn back alone, the engine's form of an element of
    ``Y`` into slot coordinates. Like :py:func:`probe_jet_to_dual_jet` it is for the engine's ``w_tilde`` and its held
    tilde variables, never for a transpose.

    Every jet axis is flipped back and each entry is divided by the metric's diagonal at its slot:

        ``jet[k] = dual_jet[order - k] / (block_weight[k]**2 * full_weight[k]**2)``.

    The dual jet and the weights are taken and checked as :py:func:`probe_jet_to_dual_jet` takes them: one array per
    mode, and a single array raises a ``TypeError`` naming :py:func:`~t3toolbox.backend.ut3_operations.unpack_vectors`
    (on a packed array the padding of a full weight would divide by zero). **Where a weight is zero this divides by
    zero**: the result is ``inf`` or ``nan`` there, and nothing is raised or warned, on numpy and on jax alike. The
    dual jet of a zero weight keeps nothing of the jet, so there is nothing to give back. The divisor is formed as the
    metric forms it, in the lowest floating precision of the dual jet's array and the weights given, so a weight whose
    square underflows there divides by zero too.

    Parameters
    ----------
    order: tuple of int
        The jet shape. ``()`` for no jets.
    dual_jet: tuple or list of NDArray
        ``len=d``, ``elm_shape=F+W+[K]+C+(Ni,)``, turned.
    block_weight: NDArray or None
        As :py:func:`probe_jet_to_dual_jet`'s. Required: pass ``None`` for none.
    full_weight: tuple or list of NDArray, or None
        As :py:func:`probe_jet_to_dual_jet`'s. Required: pass ``None`` for none.

    Returns
    -------
    tuple of NDArray
        The jet, one array per mode, with the shapes of ``dual_jet``.

    Raises
    ------
    TypeError, ValueError
        As :py:func:`probe_jet_to_dual_jet`.

    See Also
    --------
    probe_jet_to_dual_jet

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.jets as jets
    >>> np.random.seed(0)
    >>> r = [np.random.randn(3, 4, N) for N in (5, 6)]                  # d = 2, F = (3,), W = (4,)
    >>> block = 0.5 + np.random.rand(2, 3)                              # (d,) + F
    >>> full = [0.5 + np.random.rand(3, 1, N) for N in (5, 6)]          # per slot and coordinate, W of 1
    >>> dual = jets.probe_jet_to_dual_jet((2,), r, block, full)
    >>> back = jets.probe_dual_jet_to_jet((2,), dual, block, full)
    >>> print(all(np.allclose(b, r_i) for b, r_i in zip(back, r)))
    True
    """

**`apply_dual_jet_to_jet`:**

    """Make an apply dual jet into a jet: the inverse of :py:func:`apply_jet_to_dual_jet`.

    As :py:func:`probe_dual_jet_to_jet`, for the apply kind's dual jet, one array ``F + W + [K] + C``, and the
    weights of :py:func:`apply_jet_to_dual_jet`: ``jet[k] = dual_jet[order - k] / (block_weight[k]**2 *
    full_weight[k]**2)``. **Where a weight is zero this divides by zero**, silently, as there.

    Parameters
    ----------
    order: tuple of int
        The jet shape. ``()`` for no jets.
    dual_jet: NDArray
        ``shape=F+W+[K]+C``, turned.
    block_weight: NDArray or None
        As :py:func:`apply_jet_to_dual_jet`'s. Required: pass ``None`` for none.
    full_weight: NDArray or None
        As :py:func:`apply_jet_to_dual_jet`'s. Required: pass ``None`` for none.

    Returns
    -------
    NDArray
        The jet, with the shape of ``dual_jet``.

    Raises
    ------
    TypeError, ValueError
        As :py:func:`apply_jet_to_dual_jet`.

    See Also
    --------
    apply_jet_to_dual_jet

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.jets as jets
    >>> np.random.seed(0)
    >>> r = np.random.randn(3, 4)                                       # F + W = (3,) + (4,)
    >>> block = np.array([1.0, 2.0, 10.0])                              # one number per slot
    >>> dual = jets.apply_jet_to_dual_jet((2,), r, block, None)
    >>> print(bool(np.allclose(jets.apply_dual_jet_to_jet((2,), dual, block, None), r)))
    True

    A zero weight divides by zero, without an error:

    >>> back = jets.apply_dual_jet_to_jet((2,), dual, np.array([1.0, 0.0, 10.0]), None)
    >>> print(np.isfinite(back).all(axis=1).tolist())                   # slot 1 is lost
    [True, False, True]
    """

**What the converters check** (note §4.5): exactly the metric's checks of the same kind, with `jet` (or `dual_jet`) in
`r`'s place, but that the probe pair refuses a single array, for the jet and for the full weight, with a `TypeError`
naming `ut3_operations.unpack_vectors` (the plan's §3.3: a packed array's padding would divide by zero in the inverse),
and that there is no scale. The divisor of the inverse is `_metric` of ones (2.0); a zero weight divides by zero
silently, under `np.errstate(divide='ignore', invalid='ignore')` on numpy, as today. A jet with `K` takes the block
weight as it is and a full weight with a size-1 axis there (D11): the metric's rule, which admits any axis between `F`
and the edge as 1 or full.

**From today's texts, kept:** the type paragraph, the definition of the turned storage and its pairing, "for the
engine's `w_tilde` and its held tilde variables, never for a transpose", the zero-weight paragraph of the inverse,
every example in substance (the apply example per slot, the two-variable one per entry, the probe one per mode and slot,
the round trip, the zero weight). **Changed:** the weight paragraphs (the two weights, checked as the metric checks
them; the `kind` paragraph gone with `kind`); "the weights are applied before the turn" said in words (mutation 3 of
note §6.4 is that line); the refusal example is a packed jet, not "a weight in the old block form"; the entries kind's
dual jet is `entries_data_metric` with no scale, said in `apply_jet_to_dual_jet`; full Parameters, Returns and Raises
sections for the two forward converters, and short ones that point to them for the inverses.

### 2.4 The derivative data (new; their source is `derivative_weight_to_taylor_weight` and `prepare_derivative_data`, `jets.py:1034-1222`)

The headers (note §4.5; precise types throughout, the probe pair ragged only; `validation` of the probe function, a
longer type, is its own group):

```python
def derivative_block_weight_to_taylor(
        order:         typ.Tuple[int, ...],     # the jet shape; F = tuple(n+1 for n in order)
        block_weight:  NDArray,                 # chosen for derivative residuals: probe (d,)+F; apply F
) -> NDArray:                                   # the Taylor block weight, its shape: slot k times k_1! ... k_m!

def prepare_probe_derivative_data(
        order:         typ.Tuple[int, ...],            # the jet shape; F = tuple(n+1 for n in order)
        y:             typ.Sequence[NDArray],          # Y* as derivatives: len=d, elm_shape=F+W+C+(Ni,)
        block_weight:  typ.Optional[NDArray] = None,   # chosen for derivatives: (d,)+F; None = ones on them

        validation:    typ.Optional[typ.Sequence[NDArray]] = None,    # as derivatives, y's form (len=d); or None
) -> typ.Tuple[
        typ.Tuple[NDArray, ...],                       # y: Y* in Taylor coordinates, len=d, the shapes of y
        NDArray,                                       # the Taylor block weight, shape=(d,)+F: k! b, or the k! table
        typ.Optional[typ.Tuple[NDArray, ...]],         # validation in Taylor coordinates, or None
]:

def prepare_apply_derivative_data(
        order:         typ.Tuple[int, ...],            # the jet shape; F = tuple(n+1 for n in order)
        y:             NDArray,                        # Y* as derivatives: shape=F+W+C
        block_weight:  typ.Optional[NDArray] = None,   # chosen for derivatives: F; None = ones on them
        validation:    typ.Optional[NDArray] = None,   # as derivatives, y's shape; or None
) -> typ.Tuple[
        NDArray,                                       # y: Y* in Taylor coordinates, the shape of y
        NDArray,                                       # the Taylor block weight, shape=F: k! b, or the k! table
        typ.Optional[NDArray],                         # validation in Taylor coordinates, or None
]:

```

**`derivative_block_weight_to_taylor`:**

    """The Taylor block weight that gives the misfit of a block weight chosen for derivative residuals: slot ``k``
    times ``k_1! ... k_m!``.

    A derivative residual is ``k_1! ... k_m!`` times the Taylor residual, so ``b[k] * (derivative residual)`` equals
    ``(b[k] * k_1! ... k_m!) * (Taylor residual)``. The weight goes the opposite way to the data, which are divided by
    the factorials, and it is the weight itself that is multiplied, not its square. Only the block weight carries the
    factorials: they are constant on a block, so a full weight chosen for the derivative residuals is passed as it is.

    One function for both kinds: the table's trailing axes are the jet axes, ``(d,) + F`` (probe) or ``F`` (apply), and
    the factorials multiply them alike. It checks shapes only: its rank is ``m`` or ``m + 1`` and its trailing ``m``
    axes are ``F`` exactly, else a ``ValueError`` (a tuple or a list is a ``TypeError``). So a weight of the type of
    ``z`` is refused by its rank or its trailing axes, but where its sizes coincide with a table's it cannot be told
    apart (an apply weight ``F + W`` with ``W = (n + 1,)`` at one jet variable reads as a probe table, the factorials
    then on its sample axis): the caller says which table it is by passing a block weight. With no jets nothing changes.
    The result is in the table's floating precision (the default float for an integer table), and on jax if the table
    is.

    >>> import numpy as np
    >>> import t3toolbox.backend.jets as jets
    >>> print(jets.derivative_block_weight_to_taylor((3,), np.array([1.0, 10.0, 10.0, 10.0])).tolist())   # apply, F
    [1.0, 10.0, 20.0, 60.0]
    >>> print(jets.derivative_block_weight_to_taylor((3,), np.ones((2, 4))).tolist())                     # probe
    [[1.0, 1.0, 2.0, 6.0], [1.0, 1.0, 2.0, 6.0]]
    >>> print(jets.derivative_block_weight_to_taylor((1, 2), np.ones((2, 3))).tolist())                   # k_1! k_2!
    [[1.0, 1.0, 2.0], [1.0, 1.0, 2.0]]

    A weight of the type of ``z`` (here one per slot, ``F + (1,)`` for ``W``), refused by its trailing axis:

    >>> jets.derivative_block_weight_to_taylor((3,), np.ones((4, 1)))    # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: derivative_block_weight_to_taylor: ...
    """

**`prepare_probe_derivative_data`:**

    """Prepare probe derivative data for a fit: the data, the validation data and the block weight, in one call.

    **The library's data coordinates are Taylor coefficients, everywhere.** Data measured as derivatives are converted
    once, at the boundary, data and block weight together, by this function, and every stored copy (the data, the
    validation data, anything compared with a model's output) stays in Taylor coordinates. The outputs of the fitted
    tensor are Taylor coefficients too; :py:func:`taylor_to_derivatives` converts them back.

    **The block weight**, one number per mode and slot (``(d,) + F``, checked), chosen for the derivative residuals,
    becomes the Taylor block weight that gives the same misfit (:py:func:`derivative_block_weight_to_taylor`: slot ``k``
    times ``k_1! ... k_m!``). With ``block_weight=None`` the default is ones in the data's own coordinates, the
    derivatives, so the block weight returned is the ``k_1! ... k_m!`` table, the same in every mode: pass it to the
    fit. That default is rarely what data with decaying jets want: their high slots then dominate. **A full weight is
    not an argument**: a full weight chosen for the derivative residuals is passed to the fit as it is (the factorials
    are constant on a block), where it multiplies the block weight returned.

    **The recipe for a weight computed from the data** (an equalizing weight, say): convert the data first, then
    compute the weight from the Taylor data; it then needs no conversion::

        y_taylor, _, _ = prepare_probe_derivative_data(order, y_derivatives)
        block_weight = equalizing_weight(data_block_norms('probe', order, y_taylor))

    Taylor coordinates widen the spread across slots by up to ``n!`` against derivatives, so an equalizing weight's
    relative floor depends on the coordinates; rescale the direction first, then equalize.

    **The data are one array per mode**, a tuple or a list of ``d`` arrays ``F + W + C + (N_i,)``, and so are the
    validation data; the data come back as tuples. A single array (data packed for the uniform layout) raises a
    ``TypeError`` naming :py:func:`~t3toolbox.backend.ut3_operations.unpack_vectors`: prepare the data ragged, then
    pack. Each array leads with ``F`` exactly; nothing else of its shape is read. The block weight returned is a new
    array, in the block weight's floating precision, or with none given in the lowest floating precision of the data
    (the default float for integer data). The result is on jax if any array given is a jax array.

    Parameters
    ----------
    order: tuple of int
        The jet shape. With no jets, ``()``, there is nothing to convert and the block weight returned is ones,
        ``shape=(d,)``.
    y: tuple or list of NDArray
        The data, as derivatives: ``len=d``, ``elm_shape=F+W+C+(Ni,)``.
    block_weight: NDArray or None
        Chosen for the derivative residuals: ``shape=(d,)+F``. ``None`` is ones on the derivatives.
    validation: tuple or list of NDArray, or None
        Validation data, as derivatives, in the form of ``y``: ``len=d``, each leading with ``F``.

    Returns
    -------
    y_taylor: tuple of NDArray
        The data in Taylor coefficients, one array per mode.
    block_weight_taylor: NDArray
        The block weight on Taylor coefficient residuals, ``shape=(d,)+F``.
    validation_taylor: tuple of NDArray, or None
        The validation data in Taylor coefficients, or ``None`` if none were given.

    Raises
    ------
    TypeError
        If ``order`` is not a tuple of integers, ``y`` or ``validation`` is a single array, or the block weight is a
        tuple or a list.
    ValueError
        If a jet shape entry is negative, an array of ``y`` or ``validation`` does not lead with ``F``, ``validation``
        has another count of arrays than ``y``, or the block weight is not of shape ``(d,) + F``.

    See Also
    --------
    prepare_apply_derivative_data
    derivative_block_weight_to_taylor
    derivatives_to_taylor

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.jets as jets
    >>> np.random.seed(0)
    >>> y_derivatives = [np.random.randn(4, 5, N) for N in (6, 7)]          # d = 2, F = (4,), W = (5,)
    >>> y, block, validation = jets.prepare_probe_derivative_data((3,), y_derivatives)
    >>> print([y_i.shape for y_i in y], block.tolist(), validation)
    [(4, 5, 6), (4, 5, 7)] [[1.0, 1.0, 2.0, 6.0], [1.0, 1.0, 2.0, 6.0]] None

    The module's docstring walks through the cases: a block weight chosen for derivatives, no weight, validation
    data, two jet variables.
    """

**`prepare_apply_derivative_data`:**

    """Prepare apply derivative data for a fit: the data, the validation data and the block weight, in one call.

    As :py:func:`prepare_probe_derivative_data`, for the apply kind: the data and the validation data are one array
    ``F + W + C`` each (a tuple or a list raises a ``TypeError``), and the block weight is one number per slot,
    ``shape=F``. With ``block_weight=None`` the block weight returned is the ``k_1! ... k_m!`` table, ``shape=F``
    (``()`` with no jets: a 0-d array of one). A full weight is not an argument: a full weight chosen for the derivative
    residuals is passed as it is. The recipe for a weight computed from the data, the precision of the block weight
    returned and what raises are :py:func:`prepare_probe_derivative_data`'s, for one array.

    Parameters
    ----------
    order: tuple of int
        The jet shape. With no jets, ``()``, there is nothing to convert and the block weight returned is one.
    y: NDArray
        The data, as derivatives: ``shape=F+W+C``.
    block_weight: NDArray or None
        Chosen for the derivative residuals: ``shape=F``. ``None`` is ones on the derivatives.
    validation: NDArray or None
        Validation data, as derivatives, leading with ``F``.

    Returns
    -------
    y_taylor: NDArray
        The data in Taylor coefficients.
    block_weight_taylor: NDArray
        The block weight on Taylor coefficient residuals, ``shape=F``.
    validation_taylor: NDArray or None
        The validation data in Taylor coefficients, or ``None`` if none were given.

    Raises
    ------
    TypeError
        If ``order`` is not a tuple of integers, or ``y``, ``validation`` or the block weight is a tuple or a list.
    ValueError
        If a jet shape entry is negative, ``y`` or ``validation`` does not lead with ``F``, or the block weight is not
        of shape ``F``.

    See Also
    --------
    prepare_probe_derivative_data
    derivative_block_weight_to_taylor

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.jets as jets
    >>> y_derivatives = np.array([[1.0], [1.0], [2.0], [6.0]])            # F + W = (4,) + (1,)
    >>> y, block, validation = jets.prepare_apply_derivative_data((3,), y_derivatives)
    >>> print(y[:, 0].tolist(), block.tolist(), validation)
    [1.0, 1.0, 1.0, 1.0] [1.0, 1.0, 2.0, 6.0] None

    The module's docstring walks through the cases: a block weight chosen for derivatives, no weight, validation
    data, two jet variables, and the probe kind.
    """

**What they check:** `derivative_block_weight_to_taylor`, a tuple or a list is a `TypeError`; rank `m` or `m + 1`
with the trailing `m` axes `F` exactly, else a `ValueError`. `prepare_*`: `y` and `validation` in the kind's form
(probe: a tuple or a list, a single array a `TypeError` naming `unpack_vectors`; apply: one array, a tuple a
`TypeError`), each array leading with `F` exactly; probe `validation` with `d` arrays; the block weight `(d,) + F` or
`F` exactly. Nothing else of `y`'s shape (no sample is given: `W` and `C` are not known here).

**Two choices in the build that the texts state** (decisions P3-4 and P3-5 of the note): with no block weight the
table returned is a fresh array (`table * ones((d,) + (1,) * m)` for probe, not `broadcast_to`, whose numpy result is
read-only: a user zeroes a block in it, as `equalizing_weight`'s docstring tells); and it is in the lowest floating
precision of `y`'s arrays (today's `prepare_derivative_data` reads mode 0's alone; the same on every input whose modes
share a dtype, which is every input of the suite and the battery).

**What I changed in the fourth implementer's draft:** `derivative_block_weight_to_taylor`'s docstring says what
raises, its precision and its backend, and shows two jet variables and the refusal of a weight of the type of `z`
(`F + (1,)`, today's per-slot form: the trap of a user who converts an old weight). Round 1, finding 4: it promises no
refusal it cannot make; it says it checks shapes only, and that a weight whose sizes coincide with a table's is read as
one (the price of one function for both kinds, plan §12.2).

### 2.5 `check_data` learns the exact shape of `y` (`jets.py:1605-1691`)

The rule after part 3 is the engine's `_check_y` (part 2): `y` has `z`'s shape, but that each `C` axis may be 1; the
`d` arrays of a probe `y` with one pattern of size-1 `C` axes (refused naming `np.broadcast_to`, as the engine does).
`_check_of_type_of_z` keeps today's rule for `check_weight` (part 4 removes it with its caller), so the build gives it
a private flag for `y`'s rule (its docstring and the flag's comment are reviewed with the build, note §10); its
messages for `y` keep "the data y", "(mode %d) has shape" and "it is of the type of z" (the tests'
`assertRaisesRegex` read them: `test_oracle_data_space.TestCheckBatch`, `test_dispatch`'s
`test_the_checkers_run_under_jit`) and add the rule: "...: exactly that shape, but that each C axis may be 1 (data
shared by a stack); never the stack of directions K".

`y`'s signature comment, before:

```python
        y:            typ.Any,                  # Y*, of the type of z: probe len=d (or (d,)+...), elm_shape=F+W+C+(Ni,); apply F+W+C; entries W+C
```

after (two lines; `typ.Any`: a per-mode object in two forms, a tuple or a list or a mode-leading array, until K2's
`PerSite`):

```python
        y:            typ.Any,                  # Y*, z's shape, only its C axes may be 1: probe len=d (or (d,)+...),
                                                #   elm_shape=F+W+C+(Ni,); apply F+W+C; entries W+C
```

The docstring, before (`:1615-1631`):

```
    The data are of the type of ``z``, on the full box ``F = (n_1 + 1, ..., n_m + 1)`` whatever the input jet sizes,
    and with the model's stack ``C``: for ``'probe'`` ``d`` arrays (a tuple, a list, or one array whose first axis is
    the mode, of length exactly ``d``), the ``i``-th of shape ``F + W + C + (N_i,)``; for ``'apply'`` one array of shape
    ``F + W + C``; for ``'entries'`` one array of shape ``W + C``. **Each axis has that size or 1**, a size of 1 meaning
    the same datum along the axis: data shared by every model of a stack have size-1 ``C`` axes, data constant over
    the samples a size-1 ``W`` axis. The rank is exact, so data of a stacked model checked without its
    ``stack_shape`` fail by rank. Data measured only up to a total degree are given in the box, with weight zero on the
    slots not measured. ``W``, ``d`` and the mode sizes are read from the sample, which is taken to be good: call
    :py:func:`check_sample` on it first. Probe data packed for the uniform layout pass only where every ``N_i`` is the
    padded ``N`` (the checkers take the unpadded form).

    **What a shape cannot say** (the trap of :py:func:`check_sample`). ``W`` is read off the sample with the jet
    shape given, which is never inferred. With a forgotten jet shape (``order = ()``), input jets read as one more
    axis of ``W``, and data whose leading axes happen to have the input jet sizes pass as data with no jets (the
    last example). Axes given in another order pass when their sizes coincide. Say the jet shape.

    This is a checker, not a guarantee: no backend function calls it (the engine checks the same rule on entry).
```

After (lines `:1615-1617` and `:1626-1629` unchanged; the inserted sentences force the re-fill from `:1618` to the
paragraph's end, `:1624`; the last paragraph is rewritten):

```
    The data are of the type of ``z``, on the full box ``F = (n_1 + 1, ..., n_m + 1)`` whatever the input jet sizes,
    and with the model's stack ``C``: for ``'probe'`` ``d`` arrays (a tuple, a list, or one array whose first axis is
    the mode, of length exactly ``d``), the ``i``-th of shape ``F + W + C + (N_i,)``; for ``'apply'`` one array of shape
    ``F + W + C``; for ``'entries'`` one array of shape ``W + C``. **The shape is exact, but that each ``C`` axis may
    be 1**: data shared by every model of a stack have size-1 ``C`` axes, and the ``d`` arrays of probe data have one
    pattern of them. Data the same for every sample are not a dataset (one sample's data passed against many): a
    size-1 ``W``, jet or edge axis is refused, as the engine refuses it. The rank is exact, so data of a stacked model
    checked without its ``stack_shape`` fail by rank. Data measured only up to a total degree are given in the box,
    with a zero block weight on the slots not measured. ``W``, ``d`` and the mode sizes are read from the sample,
    which is taken to be good: call :py:func:`check_sample` on it first. Probe data packed for the uniform layout pass
    only where every ``N_i`` is the padded ``N`` (the checkers take the unpadded form).

    **What a shape cannot say** (the trap of :py:func:`check_sample`). ``W`` is read off the sample with the jet
    shape given, which is never inferred. With a forgotten jet shape (``order = ()``), input jets read as one more
    axis of ``W``, and data whose leading axes happen to have the input jet sizes pass as data with no jets (the
    last example). Axes given in another order pass when their sizes coincide. Say the jet shape.

    This is a checker, not a guarantee: no backend function calls it but
    :py:meth:`~t3toolbox.backend.fitting.LeastSquaresBatch.check`, itself a checker (the engine checks the same rule
    on entry). It is the checker of ``y`` and of a residual, not of a weight, whose ``W`` axes may be 1: the batch's
    weight is checked by :py:func:`check_weight`.
```

The examples, before (`:1666-1669`):

```
    >>> jets.check_data('apply', (2,), line, np.zeros((3, 7)))                         # F + W: good
    >>> jets.check_data('probe', (2,), line, [np.zeros((3, 7, N)) for N in (4, 5, 6)])
    >>> jets.check_data('apply', (2,), line, np.zeros((3, 7, 2)), stack_shape=(2,))    # F + W + C, C = (2,)
    >>> jets.check_data('apply', (2,), line, np.zeros((3, 1, 1)), stack_shape=(2,))    # one datum per slot: good
```

after: the last of these four lines becomes

```
    >>> jets.check_data('apply', (2,), line, np.zeros((3, 7, 1)), stack_shape=(2,))    # shared by the stack: good
```

and after the example "Data of a stacked model, checked without its stack, fail by rank:" (`:1678-1683`) a new one:

```
    One datum per slot, the same for every sample, is not a dataset (a ``W`` of 1):

    >>> jets.check_data('apply', (2,), line, np.zeros((3, 1)))  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: the data y of the apply kind has shape (3, 1); ...   (the line to be pasted from the build's run)
```

"See Also" is unchanged (`check_weight` stays until part 4).

**What I changed in the fourth implementer's draft, and why:**
- "This is a checker, not a guarantee: no backend function calls it ... is now exact; it stays": it is not exact; the
  batch's `check` (`backend/fitting.py:201`) calls it since part 0. Rewritten as in the module docstring.
- The O3 sentence existed twice, differently (here, "It checks ``y``, not a full weight, whose ``W`` axes may be 1: the
  batch's check checks both", and in §7, "It is the checker of ``y`` (and of a residual): a full weight ... is refused
  by it, and is checked by the batch's check"). On part 3's tree the batch has no full weight: its one weight is
  checked by `check_weight`. One sentence now, true of part 3 (part 4 rewrites it with `check_weight`'s removal); §7's
  item is marked as superseded by this one.
- The re-filled lines written out (the draft left them to the build); "with weight zero" made "with a zero block
  weight" (the weight per slot is now named); the two `y` refusal sentences kept as drafted.

**`check_sample` and `check_weight`: the same false sentence** (the orchestrator's ruling 2 on the prose note: fixed in
part 3, one line each, as `check_data`'s). Both are called by the batch's `check` since part 0.

`check_sample`, `jets.py:1492`, before:

```
    This is a checker, not a guarantee: no backend function calls it.
```

after (two lines):

```
    This is a checker, not a guarantee: no backend function calls it but
    :py:meth:`~t3toolbox.backend.fitting.LeastSquaresBatch.check`, itself a checker.
```

`check_weight`, `jets.py:1717`, before:

```
    This is a checker, not a guarantee: no backend function calls it (the engine checks the same rule on entry).
```

after (three lines; "the same rule" is untrue too since part 2, whose engine reads this weight as the full weight and
refuses a size-1 jet or edge axis that `check_weight` passes):

```
    This is a checker, not a guarantee: no backend function calls it but
    :py:meth:`~t3toolbox.backend.fitting.LeastSquaresBatch.check`, itself a checker. The engine checks a stricter rule
    on entry: the oracle passes the weight to it as the full weight, whose jet and edge axes are exact.
```

### 2.6 The other texts of `jets.py` that part 3 changes

- `derivatives_to_taylor` (`:898-911`, `:937-941`) points to the new functions and loses its reference to the removed
  pair. Before:

```
    The library holds a jet as Taylor coefficients, the coefficient of ``s_1^k_1 ... s_m^k_m`` in slot ``k``. The
    mixed derivative ``d^k / ds^k`` at ``s = 0`` is ``k_1! ... k_m!`` times it. Data measured as derivatives are
    converted with this function before they are given to a fit (or with :py:func:`prepare_derivative_data`, which
    also takes care of the weight). With no jets nothing changes (the entries kind: its data as they are).

    This converts a measurement, an element of ``Y*`` (data, a residual, an output). An element of ``Y`` (what
    :py:func:`data_metric` returns, what a transpose takes) converts the contragredient way: its pairing with a
    measurement must not change, so slot ``k`` is multiplied where a measurement's is divided, and the conversion of an
    element of ``Y`` from derivative to Taylor coordinates is :py:func:`taylor_to_derivatives`.

    ``kind`` says which type the jets are of. For ``'probe'`` one array per mode, taken along the first axis of
    ``jets`` (a tuple, a list, or an array packed for the uniform layout, ``(d,) + F + ...``), and a tuple is
    returned; for ``'apply'`` and ``'entries'`` one array, its leading axes the jet axes. A tuple given with
    ``kind='apply'`` is not of the apply type (see :py:func:`jet_to_dual_jet`); nothing here checks for it.
    ...
    See Also
    --------
    taylor_to_derivatives
    derivative_weight_to_taylor_weight
    prepare_derivative_data
```

  After (`:898-899` unchanged; `:900-901` re-filled; `:903` and `:905-910` unchanged; `:904` and `:911` changed; the
  See Also's last two entries):

```
    converted with this function before they are given to a fit (or with :py:func:`prepare_probe_derivative_data` or
    :py:func:`prepare_apply_derivative_data`, which also convert the block weight). With no jets nothing changes (the
    entries kind: its data as they are).
    ...
    a data metric returns, what a transpose takes) converts the contragredient way: its pairing with a
    ...
    ``kind='apply'`` is not of the apply type (see the module docstring); nothing here checks for it.
    ...
    taylor_to_derivatives
    derivative_block_weight_to_taylor
    prepare_probe_derivative_data
    prepare_apply_derivative_data
```

- `taylor_to_derivatives` (`:986-989`), before:

```
    The reverse of :py:func:`derivatives_to_taylor`, for a user who wants an output of the library (which is
    always in Taylor coefficients) as mixed derivatives. On an element of ``Y`` (the dual side, :py:func:`data_metric`'s
    result) it is the conversion the other way, from derivative to Taylor coordinates (see
    :py:func:`derivatives_to_taylor`). ``kind`` says which type the jets are of, in the same way:
```

  after, `:987` only:

```
    always in Taylor coefficients) as mixed derivatives. On an element of ``Y`` (the dual side, what a data metric
```

  and `:988` "result) it is the conversion ..." becomes "returns) it is the conversion the other way, from derivative
  to Taylor coordinates (see" (the same line, its first word changed).
- `__all__`: under "# The data metric" the three metrics before `data_metric` and `blocks_to_weight`; under "# The dual
  jet" the four converters in the pair's place; under "# Derivative data" `derivative_block_weight_to_taylor`,
  `prepare_probe_derivative_data`, `prepare_apply_derivative_data` beside the two they succeed. The comment "# The
  checkers of a sample, its data and its weight" stays.
- `prepare_derivative_data`'s last sentence (`:1204-1205`), "The module's docstring walks through the cases: a weight
  chosen for derivatives, no weight, validation data, two jet variables, and the probe kind.", is untrue once the
  walk-through is on the new functions. After (two lines):

```
    The module's docstring walks through the same cases with :py:func:`prepare_apply_derivative_data` and
    :py:func:`prepare_probe_derivative_data`, whose block weight, placed by :py:func:`blocks_to_weight`, is the weight
    returned here.
```

  (`k1/check_math.py` check 6: today's weight is the new block weight reshaped, bitwise.)
- `data_metric`, `blocks_to_weight`, `derivative_weight_to_taylor_weight`, `check_weight` and the rest of
  `prepare_derivative_data`: their texts do not change in part 3 (each is still true of its function; they refer to
  one another and to functions that stay). `data_metric`'s code changes (2.0), its text does not.

### 2.7 The batch's texts that part 3 makes false (`backend/fitting.py`)

`check_data` is called by `LeastSquaresBatch.check`, whose docstring states the old rule for `y`; and the class
docstring's `y` bullet states it too. **The class docstring's sentence was due in part 2** (§1.2: "the `y` sentence
... arrives in part 2 (the engine)") and is not in the working tree: on part 2's tree the class says that `y` may have
size-1 `W` axes, which the engine refuses. I write both here so that part 3 makes them true. **Ruled (the
orchestrator, ruling 1 on the prose note): both stay in part 3**; part 2's review is finished on its present tree, and
the class sentence is recorded as stale between parts 2 and 3 (the branch is squashed).

The class docstring, `backend/fitting.py:84-89`, before:

```
    - ``y`` and ``weight``: **of the type of** ``z``, with the model's stack of base points ``C``: probe
      ``F+W+C+(Ni,)`` per mode (a tuple or a list of ``d`` arrays, or one array whose first axis is the mode; packed
      ``(d,)+F+W+C+(e,)`` on the uniform layout), apply ``F+W+C``, entries ``W+C``; each axis 1 or that size, a size of
      1 meaning the same along the axis (data shared by a stack have size-1 ``C`` axes, a weight per slot size-1 ``W``,
      ``C`` and edge axes). :py:func:`~t3toolbox.backend.jets.blocks_to_weight` makes a weight from one value per
      block. ``weight=None`` is ones.
```

After (the first two lines unchanged; the rest re-filled. The edge is `N` now, not "1 or `N`"; a weight with a size-1
edge or jet axis is refused when the oracle passes it to the engine, so "a weight per slot size-1 ... edge axes" and
the pointer to `blocks_to_weight`, whose probe weight has an edge of 1, would mislead on this tree):

```
    - ``y`` and ``weight``: **of the type of** ``z``, with the model's stack of base points ``C``: probe
      ``F+W+C+(Ni,)`` per mode (a tuple or a list of ``d`` arrays, or one array whose first axis is the mode; packed
      ``(d,)+F+W+C+(N,)`` on the uniform layout), apply ``F+W+C``, entries ``W+C``. ``y`` has exactly that shape but
      that each ``C`` axis may be 1 (data shared by a stack). The weight has each axis 1 or that size, a size of 1
      meaning the same along the axis; the oracle passes it to the engine as the full weight, so its mode, jet and
      edge axes are full. ``weight=None`` is ones.
```

`LeastSquaresBatch.check`'s docstring, `:182-187`, before:

```
        '''Check this batch structurally against a model's mode sizes ``shape`` and stack ``stack_shape``, on its
        ragged form (check before packing): the sample against the jet shape and ``shape``
        (:py:func:`~t3toolbox.backend.jets.check_sample`), the data and the weight against the sample and the model's
        stack (``check_data``, ``check_weight``: each of the type of ``z``, every axis 1 or ``z``'s size); raise a
        ``ValueError`` naming what is wrong. Data of a stacked model checked without its ``stack_shape`` fail by rank.
        A checker: the oracle's ``query`` does not call it; the frontend does, where a batch enters.
```

After (the first two lines unchanged; the rest re-filled; the doctest is unchanged, its `y` with `C` of 1 is legal):

```
        '''Check this batch structurally against a model's mode sizes ``shape`` and stack ``stack_shape``, on its
        ragged form (check before packing): the sample against the jet shape and ``shape``
        (:py:func:`~t3toolbox.backend.jets.check_sample`), ``y`` against the sample and the model's stack, ``z``'s
        shape exactly but that each ``C`` axis may be 1 (``check_data``), and the weight, each axis 1 or ``z``'s size
        (``check_weight``); raise a ``ValueError`` naming what is wrong. Data of a stacked model checked without its
        ``stack_shape`` fail by rank. A checker: the oracle's ``query`` does not call it; the frontend does, where a
        batch enters.
```

### 2.8 What part 3 turns red or green, and the files it touches (read from the code; the list itself is recorded by a run)

**Turns red** (besides part 2's list, `k1/part2_EXPECTED_RED.txt`, which stays red until part 4): **I expect no new red
node.** Read test by test:

1. The direct calls of a batch's `check` (the only backend caller of `check_data`):
   `tests/test_least_squares_oracle.py::TestTheBatch::test_check` (`:476`, `:489`): its good batch's `y` is the
   target's own output (`Fixture.batch`, `data_of`), exact, so it stays green, and its bad cases stay refused;
   `tests/test_oracle_data_space.py::TestCheckBatch` (`:138-158`): its `shared_y` has a `C` of 1 (legal), the others
   exact or refused already; its `assertRaisesRegex(ValueError, 'of the type of z')` holds if the message keeps that
   phrase (2.5). `tests/test_dispatch.py`'s `test_the_checkers_run_under_jit` (`:777-812`): its `y`s are exact; its
   `'the data y'` regex holds.
2. Fits through the frontend's `prepare_batch(check=True)` whose `y` has a size-1 `W`, jet or edge axis: none (the
   reviewer's recording run over 21 files, round 1 §6; part 2's red fits are red for their weights, or for a `y` that
   reaches the engine without a `check`), so no cause in part 2's red record moves. The one node newly refused at
   `check_data` is `test_jets.py:773`, which part 3 rewrites.
3. `test_block_sums.TestSharedData`'s "shared by the samples" `y` reaches neither the engine nor `check_data` (the
   oracle's `y_block_sumsq` only; part 2's handover): it stays green until part 4 rewrites it.

**Turns green:** nothing of part 2's list (the fits reach the engine through the bridge with the batch's one weight
until part 4). The page `docs/fitting_and_optimization.md` and the four examples stay red (part 4).

**Not red, by design:** `data_metric` (routed through `_metric`, bitwise), `blocks_to_weight`,
`derivative_weight_to_taylor_weight`, `prepare_derivative_data`, `check_weight` keep their behaviour; their tests stay
green and move in parts 4 and 5.

**The test files part 3 touches** (the note's §6.1 part-3 row, every use of the removed pair found by grep in
`tests/`; corrected against the fourth implementer's list):
- `tests/test_jets.py`: `TestDualJet` (`:111-398`, onto the four converters: the dual jet as the weights then the turn,
  against loops with an asymmetric block table and a full weight; no weight is the turn; the round trip; the pairing;
  the zero weight; the refusals of note §4.5, the packed probe jet among them; the kind-in-the-name rule replaces
  `test_kind_decides_the_type...`, `test_an_object_of_the_other_type...` and `test_the_four_functions_take_kind_then_order`;
  the precision; the 0-d input); `TestDerivativeData` (`:400-600`: the new functions beside `derivatives_to_taylor` /
  `taylor_to_derivatives`, K6's, which stay; `derivative_block_weight_to_taylor` against factorials written out at
  `(2, 1)`; the objective on derivatives reproduced with a full weight passed unchanged beside it); `TestCheckers`'
  `check_data` rows (`:707-788`: `y` exact but `C`; the `C` pattern across modes; a `W`, jet or edge axis of 1
  refused); `check_weight`'s rows stay (part 4). `test_every_public_function_has_a_doctest` (`:905`) then covers the
  nine new functions (each text above has one). `TestFrontendReach` (`:936`): its list of names `t3toolbox.fitting`
  must not re-export names the removed pair; the four converters take its place (round 1, finding 5).
- `tests/test_data_metric.py`: **gains** the three metrics' tests (note §6.3: against loops over every index with
  both weights, either, neither; probe ragged and packed, apply, entries; `F`, `W`, `C`, `K` distinct and equal; the
  refusals of the table, the E3b coincidence among them; the precision over three dtypes). `data_metric`'s own classes
  (`TestValues`, `TestStructure`, `TestPrecision`) and `TestBlocksToWeight` stay until part 5, `TestBatchMethod` until
  part 4 (the draft's "rewritten for the three metrics" would have deleted the tests of a function that stays). One
  test changes: `TestBlocksToWeight.test_through_the_metric_it_is_the_old_block_weighting_bitwise` (`:259-286`) calls
  `jet_to_dual_jet` (`:277`): onto `probe_jet_to_dual_jet` / `apply_jet_to_dual_jet` with the blocks as the block
  weight (entries: `entries_data_metric`), the subject (the bridge is bitwise) kept.
- `tests/test_type_laws.py`: `TestConverters` (`:91-113`) and `TestTheLawsCatch.test_the_jet_law_catches...`
  (`:174-190`, its "swapped" converter at `:188`; the draft named only `TestConverters`). `TestDataMetric`
  (`:46-89`) calls `data_metric` and `blocks_to_weight`, which stay: unchanged.
- `tests/test_dispatch.py`: the pair's rows (`:521-523`, `:547-549`, `:556`, `:686-688`, `:708-709`, `:724-727`,
  `:733`) onto the converters, and rows added for the three metrics, the four converters,
  `derivative_block_weight_to_taylor` and the two `prepare_*` (jit and jax-in, jax-out, as the old rows).
- `tests/test_jax_absent.py`: `:183-184` and `:197` (the draft named the first two) onto the converters, and the new
  functions added to the subprocess's list.
- Read, not changed unless the run says so: `tests/test_sampling_typed.py`, `tests/test_transposes_typed.py` (they
  call `data_metric`, which stays).

### 2.9 For the build: what the texts above commit the code to (not prose; for the implementer and the reviewer)

- The three metrics check as 2.2 says and then call `_metric` per array (probe ragged: mode `i` with `block[i]` and
  `full[i]`; packed: the whole table and the packed full weight; apply and entries: the one array); `xnp` read over
  `(r, block_weight, full_weight, minibatch_scale)`.
- `entries_data_metric` is `apply_data_metric`'s check and call at `order = ()` with its own name in the messages.
- The converters: the metric's check of their kind, then `_flipped(_metric(..., None, xnp), m)`; the inverse casts
  the dual jet to the metric's dtype (the lowest of the dual jet's array and the weights given), flips back, and divides
  by `_metric` of ones (2.0) when a weight is given.
- `data_metric` through `_metric`; `_omega_squared` deleted; the pair deleted; `__all__` (2.6).
- `prepare_*`: 2.4's checks; `_scale_slots` for `y` and `validation`; the block weight by
  `derivative_block_weight_to_taylor`, or the fresh `k!` table in the lowest precision of `y`.
- The doctests' outputs are pasted from the build's run (the prototype's are above). No function of `jets.py` may call
  a function named `check_*` (`test_no_backend_module_calls_a_checker`): the new checks are private helpers.
- **Messages the tests match on, kept** (the orchestrator's ruling 4): `check_data`'s refusals of `y` keep "the data
  y", "(mode %d) has shape" and "of the type of z" (`test_oracle_data_space.TestCheckBatch`'s `assertRaisesRegex(...,
  'of the type of z')`, `test_dispatch`'s `test_the_checkers_run_under_jit` with `'the data y'`, `test_jets`' rows that
  part 3 does not rewrite).
- **Backend dispatch** (round 1, finding 7): every new function reads numpy against jax from all its array inputs, as
  its text promises: the metrics over `(r, block_weight, full_weight, minibatch_scale)`, the converters over the jet
  and both weights, `prepare_*` over `y`, `block_weight` and `validation`, `derivative_block_weight_to_taylor` over the
  table. `test_dispatch`'s new rows include a jax block weight beside numpy data, for each.
- **The inverse converters with a zero or underflowing weight** (the reviewer's mathematics): `nan` for a dual jet made
  with that weight (`0/0`), `inf` for a nonzero one, and a square that underflows divides by zero too, silently on
  numpy (`np.errstate`) and jax; the texts say so, and a test keeps it (today's
  `test_the_backend_inverse_divides_by_a_zero_weight_and_raises_nothing`, onto the converters).
- **Ruling 50's carried items, the first step of the build:** the engine's and `computed_names`' `block_weight`
  annotated `typ.Optional[typ.Union[NDArray, float]]`; the two gaps of `test_engine_data_space.py`
  (`r_block_sumsq` compared in `TestAgainstTheReference`; `y`'s uniform mask tested without a masked full weight beside
  it); `_weighted_sum`'s sentence: no edit (2.0). And its note for the tests: a mutant that takes `_metric`'s dtype from
  the data alone is caught by the public metrics' dtype tests, not through the engine.
- **Not part 3's** (ruling 3): `docs/contributor/signature_style.md` cites `data_metric`'s signature as its exemplar;
  part 5, which deletes `data_metric`, decides in its prose round what the page shows instead.

### 2.10 Review r1 of part 3: the texts changed by its fixes (the sixth implementer, 2026-12-01)

`K1_part3_RESPONSE_r1.md`. Every hunk of `jets.py` against the tree before the fixes, as a unified diff (`-` before,
`+` after; line numbers of the tree before, then after). The code hunks are shown with the texts, being few: the
new private `_taylor_block_weight` (finding 1), the two calls of it, the messages of `_read_block_weight` and
`_read_full_weight` (finding 2), the re-split `TypeError` (finding 3). The texts: `derivative_block_weight_to_taylor`'s
"a new array, also with no jets"; one sentence per function, the same words each time, in the three metrics, the
four converters and the two `prepare_*` (the ruling on the class: with nothing to apply, the result may be the input
itself or a view of it; copy before writing into it).

Review r2 (the orchestrator's wording, applied by the seventh implementer): "is the input itself" became "may be the
input itself" in the eight sentences below (on jax the converters return new arrays and the `prepare_*` move numpy
data onto jax, so "is" over-claimed); two of them re-split one word earlier to stay within 120 columns
(`probe_dual_jet_to_jet`, `probe_data_metric`). The diff below shows the text as it now stands.

```diff
@@ -327,0 +328,16 @@
+def _taylor_block_weight(
+        block_weight:  typ.Any,             # a block table: (d,)+F or F, checked by the caller
+        order:         typ.Tuple[int, ...],
+        lead:          int,                 # 1 for a probe table (its mode axis first), else 0
+        xnp,
+) -> NDArray:                               # a new array: slot k times k_1! ... k_m!; with no jets a copy
+    '''The Taylor block weight of a block table chosen for derivative residuals: a new array in the table's floating
+    precision (the default float for an integer table), also with no jets, so that a caller who writes into it (a
+    zero on a block) never writes into its own table. With jets, :py:func:`_taylor_weight` on that copy.'''
+    dtype = _lowest_precision_dtype(xnp, block_weight)
+    if dtype is None:
+        dtype = np.dtype(xnp.result_type(float))
+    table = xnp.array(block_weight, dtype=dtype)            # a copy, on numpy and on jax
+    return _taylor_weight(table, order, lead, xnp) if order else table
+
+
@@ -392,3 +408,3 @@
-        raise ValueError('%s: the block weight has shape %s; the block weight of the %s kind at the jet shape %s has '
-                         'exactly the block shape %s (a block is %s)' % (name, got, kind, order, tuple(expected),
-                                                                          _BLOCKS[kind]))
+        where = '' if kind == 'entries' else ' at the jet shape %s' % (order,)       # the entries kind has no jets
+        raise ValueError('%s: the block weight has shape %s; the block weight of the %s kind%s has exactly the block '
+                         'shape %s (a block is %s)' % (name, got, kind, where, tuple(expected), _BLOCKS[kind]))
@@ -429,5 +445,7 @@
-        raise ValueError('%s: the full weight%s has shape %s, against %s: it has their rank, %s exact, and each axis '
-                         'between them 1 or their size' % (name, where, full_shape, r_shape,
-                                                            'the mode axis, the jet axes and the edge' if exact_lead
-                                                            and edge and not where else
-                                                            'the jet axes and the edge' if edge else 'the jet axes'))
+        if edge:                                            # probe: packed (no mode named), or one mode's array
+            exact = 'the mode axis, the jet axes and the edge' if not where else 'the jet axes and the edge'
+        else:                                               # apply; entries has no jets, so nothing but the rank
+            exact = 'the jet axes' if exact_lead else ''
+        raise ValueError('%s: the full weight%s has shape %s, against %s: it has their rank, %s' % (
+            name, where, full_shape, r_shape, ('%s exact, and each axis between them 1 or their size' % exact) if exact
+            else 'and each axis 1 or their size'))
@@ -571 +589 @@
-        block_taylor = _taylor_weight(block_weight, order, len(d), xnp)
+        block_taylor = _taylor_block_weight(block_weight, order, len(d), xnp)
@@ -614 +632,2 @@
-    ``K``. The dtype is :py:func:`probe_data_metric`'s.
+    ``K``. The dtype is :py:func:`probe_data_metric`'s. With nothing to apply (no weight, a floating jet), the result
+    may be the input itself or a view of it; copy before writing into it.
@@ -700 +719,2 @@
-    so nothing to turn: its dual jet is :py:func:`entries_data_metric` with no scale.
+    so nothing to turn: its dual jet is :py:func:`entries_data_metric` with no scale. With nothing to apply (no
+    weight, a floating jet), the result may be the input itself or a view of it; copy before writing into it.
@@ -794 +814,2 @@
-    square underflows there divides by zero too.
+    square underflows there divides by zero too. With nothing to apply (no weight, a floating dual jet), the result
+    may be the input itself or a view of it; copy before writing into it.
@@ -851 +872,2 @@
-    full_weight[k]**2)``. **Where a weight is zero this divides by zero**, silently, as there.
+    full_weight[k]**2)``. **Where a weight is zero this divides by zero**, silently, as there. With nothing to apply
+    (no weight, a floating dual jet), the result may be the input itself or a view of it; copy before writing into it.
@@ -1012 +1034,2 @@
-    module follow the same rule.
+    module follow the same rule. With nothing to apply (no weight and no scale, a floating ``r``), the result may be
+    the input itself or a view of it; copy before writing into it.
@@ -1076 +1099,2 @@
-    list. The dtype is :py:func:`probe_data_metric`'s.
+    list. The dtype is :py:func:`probe_data_metric`'s. With nothing to apply (no weight and no scale, a floating
+    ``r``), the result may be the input itself or a view of it; copy before writing into it.
@@ -1125 +1149,3 @@
-    required (``None`` written out). What raises and the dtype are :py:func:`apply_data_metric`'s.
+    required (``None`` written out). What raises and the dtype are :py:func:`apply_data_metric`'s. With nothing to
+    apply (no weight and no scale, a floating ``r``), the result may be the input itself or a view of it; copy before
+    writing into it.
@@ -1762,2 +1788,2 @@
-    The result is in the table's floating precision (the default float for an integer table), and on jax if the table
-    is.
+    The result is a new array, also with no jets, in the table's floating precision (the default float for an integer
+    table), and on jax if the table is.
@@ -1784,2 +1810,2 @@
-        raise TypeError('derivative_block_weight_to_taylor: it converts a block weight chosen for derivative residuals, '
-                        'one array, (d,)+F or F; got %s (with no weight, prepare_probe_derivative_data and '
+        raise TypeError('derivative_block_weight_to_taylor: it converts a block weight chosen for derivative '
+                        'residuals, one array, (d,)+F or F; got %s (with no weight, prepare_probe_derivative_data and '
@@ -1794 +1820 @@
-    return _taylor_weight(block_weight, order, len(shape) - m, xnp)
+    return _taylor_block_weight(block_weight, order, len(shape) - m, xnp)
@@ -1837 +1863,3 @@
-    (the default float for integer data). The result is on jax if any array given is a jax array.
+    (the default float for integer data). The result is on jax if any array given is a jax array. With nothing to
+    apply to the data (no jets), the data and the validation data returned may be the input itself or a view of it;
+    copy before writing into them.
@@ -1908 +1936,2 @@
-    returned and what raises are :py:func:`prepare_probe_derivative_data`'s, for one array.
+    returned, what raises and what comes back as given with no jets are :py:func:`prepare_probe_derivative_data`'s,
+    for one array.
```

---

## 3. Part 2: the engine, its steps, the private core of `jets`, the oracle's bridge (in full)

Written 2026-11-26 by the third implementer, at `31e3d100`; each "before" is that tree's text, each "after" describes
the code **after part 2** (the forms of D1 unchanged, masking by a product until K5). Where a paragraph changes by a
sentence, the lines shown are the changed ones and their neighbours as anchors; every other line stays byte for byte.
The note's §4.2 table is the rule the engine enforces, and the texts say no more than it.

### 3.1 `sampling_variables`: the signature's shape comments (`sampling_variables.py:1687-1690`)

Before:

```python
        y:                 typ.Optional[typ.Any] = None,     # the data: Y*, of the type of z, each axis 1 or z's size:
                                                             #   probe len=d, elm_shape=F+W+C+(Ni,); apply F+W+C; entries W+C
        weight:            typ.Optional[typ.Any] = None,     # omega, of the type of z likewise (no K); None = ones
```

After (the note's §4.2, verbatim):

```python
        y:                 typ.Optional[typ.Any] = None,     # the data: Y*, z's shape, only its C axes may be 1:
                                                             #   probe len=d, elm_shape=F+W+C+(Ni,); apply F+W+C; entries W+C
        block_weight:      typ.Optional[NDArray] = None,     # one number per block, exact: probe (d,)+F; apply F;
                                                             #   entries (); None = ones
        full_weight:       typ.Optional[typ.Any] = None,     # one per measured number: z's shape, its W and C axes 1 or
                                                             #   full, never K; None = ones
```

`computed_names` (`:1587`), before `        weight:            typ.Optional[NDArray] = None,     # not read`; after:

```python
        block_weight:      typ.Optional[NDArray] = None,     # not read
        full_weight:       typ.Optional[typ.Any] = None,     # not read
```

and in its docstring (`:1600`) "The sample, the weight, the jet sizes and every value" becomes "The sample, the two
weights, the jet sizes and every value" (that line only; the next line is unchanged).

### 3.2 `sampling_variables`: the parameter entries (`:1743-1752`)

Before:

    y: sequence of NDArray or NDArray, optional
        The data, of the type of ``z``: probe ``len=d`` (a tuple, a list, or one array whose first axis is the mode),
        ``elm_shape=F+W+C+(Ni,)``; apply ``shape=F+W+C``; entries ``shape=W+C``; each axis 1 or that size (a size of 1
        is the same datum along the axis: data shared by a stack have size-1 ``C`` axes). Needed for ``r`` and what
        reads it. On the uniform layout probe data may come ragged (packed here) or packed, ``(d,)+F+W+C+(e,)`` with
        the edge ``e`` 1 or ``N``.
    weight: sequence of NDArray or NDArray, optional
        ``omega``, of the type of ``z`` as ``y`` is, never with the stack of directions ``K`` (the engine places it
        against ``Jp``); it enters squared, through :py:func:`~t3toolbox.backend.jets.data_metric` at ``gamma = 1``.
        ``None`` is ones. :py:func:`~t3toolbox.backend.jets.blocks_to_weight` makes one from a value per block.

After:

    y: sequence of NDArray or NDArray, optional
        The data, of the type of ``z``, with ``z``'s shape exactly but that each ``C`` axis may be 1 (data shared by
        a stack): probe ``len=d`` (a tuple, a list, or one array whose first axis is the mode),
        ``elm_shape=F+W+C+(Ni,)``; apply ``shape=F+W+C``; entries ``shape=W+C``. The ``d`` arrays of a probe ``y``
        have one pattern of size-1 ``C`` axes. Needed for ``r`` and what reads it. On the uniform layout probe data
        may come ragged (packed here) or packed, ``(d,)+F+W+C+(N,)``.
    block_weight: NDArray, optional
        One number per block, exactly the block shape: probe ``shape=(d,)+F`` (a mode at a slot), apply ``F`` (a
        slot), entries ``()`` (all of the data); one array (a number for entries), the same on both layouts, never a
        tuple or a list (a ``TypeError``). It sits on the leading axes of ``r`` (row ``i`` on the jet axes of mode
        ``i``), so it needs no placement against a stack of directions. ``None`` is ones.
    full_weight: sequence of NDArray or NDArray, optional
        One number per measured number, of the type of ``z``: ``z``'s shape, but that each ``W`` and each ``C`` axis
        may be 1 (the same for every sample, or every element of the stack); never the stack of directions ``K`` (the
        engine places it against ``Jp``). For probe the forms of ``y`` (on the uniform layout ragged, packed here, or
        packed ``(d,)+F+W+C+(N,)``), the ``d`` arrays with one pattern of size-1 ``W`` and ``C`` axes. ``None`` is
        ones. The two weights multiply: the rows that read them apply ``block_weight**2 * full_weight**2`` (the data
        metric at ``gamma = 1``).

### 3.3 `sampling_variables`'s docstring, "The engine checks what it needs" (`:1708-1710`)

Before (the changed lines, `:1708-1710`):

        ``w[0]``, and every direction the ``K + C`` of the first (a size-1 axis would broadcast silently); ``y`` and the
        weight are of the type of ``z``, each array of ``z``'s rank and each axis 1 or ``z``'s size (for probe exactly
        ``d`` arrays), or a ``ValueError``. It does not check the mode sizes of the sample against the frame's or the jet

After:

        ``w[0]``, and every direction the ``K + C`` of the first (a size-1 axis would broadcast silently); ``y`` has
        ``z``'s shape but for ``C`` axes of 1, the full weight ``z``'s shape but for ``W`` and ``C`` axes of 1, the
        ``d`` arrays of a probe ``y`` or full weight agree in everything but the edge, and the block weight has the
        block shape exactly, or a ``ValueError`` (a block weight given as a tuple or a list: a ``TypeError``). It does
        not check the mode sizes of the sample against the frame's or the jet

(The next line, "sizes (the checkers of :py:mod:`t3toolbox.backend.jets`), and nothing numerical: ...", is unchanged;
the inserted words force only the four lines shown.)

### 3.4 The module docstring of `sampling_variables`

**`reads` (`:24-26`).** Before: "an argument of the call (``w``, the sample; ``y``; / ``weight``; ``Vc``)." After, the
same two lines with ``weight`` replaced:

    makes; a store of the frame (``D``, ``U``, ``L``, ``R``); an argument of the call (``w``, the sample; ``y``;
    ``block_weight``; ``full_weight``; ``Vc``). A sweep's carry is its first argument and is not listed; its first

(measured: 112 and 114 columns; no other line moves.)

**The table rows** (`:54-56`, `:84`, `:93`, `:183`; the columns, `Type` included, unchanged; only the `reads` cell):

    | `f` | whole | `f_step` | `r`, `block_weight`, `full_weight` |  | no |  |
    | `r_block_sumsq` | whole | `r_block_sumsq_step` | `r`, `block_weight`, `full_weight` |  | no |  |
    | `w_tilde` | whole | `w_tilde_step` | `r`, `block_weight`, `full_weight` |  | no |  |
    | `Jp_norm_sq` | whole | `Jp_norm_sq_step` | `Jp`, `block_weight`, `full_weight` |  | yes |  |
    | `_Jp.w_tilde` | whole | `w_tilde_step` | `Jp`, `block_weight`, `full_weight` |  | yes |  |

(the last row twice, `:93` and `:183`, as today). The `Rule` rows in code (`:385-387`, `:415`, and the twin's) read
the same tuples. None of the four fits the table's 31-character `reads` column (37 and 38 characters), so the four
rows take the table's existing overflow form (`:393-406`): the row stops after `reads`, and the later columns go on a
continuation line in their own columns. No other row moves. As they will stand:

```python
    Rule('f',              ('whole', 'f_step'),             ('r', 'block_weight', 'full_weight'),
                                                                                           _NONE,             False),
    Rule('r_block_sumsq',  ('whole', 'r_block_sumsq_step'), ('r', 'block_weight', 'full_weight'),
                                                                                           _NONE,             False),
    Rule('w_tilde',        ('whole', 'w_tilde_step'),       ('r', 'block_weight', 'full_weight'),
                                                                                           _NONE,             False),
```

and at `:415`:

```python
    Rule('Jp_norm_sq',     ('whole', 'Jp_norm_sq_step'),    ('Jp', 'block_weight', 'full_weight'),
                                                                                           _NONE,             True),
```

**The held `Jp` paragraph (`:121-123`).** Before:

    **holding any vector of** ``Jp``'s **shape as** ``Jp`` **gives** ``J^T`` **of that vector** (the seed is the data metric
    of the held vector at ``gamma = 1``, ``weight**2`` times it, turned; with no weight, the vector itself). The transposes
    take this route for ``c``, an element of ``Y`` with the shape of ``z`` (they pass no weight), with a stack ``K`` read

After (the middle line only):

    of the held vector at ``gamma = 1``, ``block_weight**2 * full_weight**2`` times it, turned; with no weight, the
    vector itself). The transposes

(the inserted words force the middle line to break; the third line is unchanged, so the paragraph keeps its lines
after it byte for byte: the build joins "The transposes" to the line it breaks into.)

**The uniform layout (`:308-312`).** Before:

    ``L`` masks, never the point's (a superset at TT slack); every Tucker-shaped input, the sample and probe's ``y``
    with the shape mask on the mode axis ``N`` (the sample's jet axes untouched: their slots are coefficients; a ``y``
    with an edge of 1 is broadcast to ``N`` by its mask, so that its value cannot reach the padding of ``r``), and probe's
    weight when its edge is ``N`` (an edge of 1 has no padding, and multiplies padding that is zero); a held
    variable with its table's masks (padding is not a value). The start values carry ones on the real slots of their end

After:

    ``L`` masks, never the point's (a superset at TT slack); every Tucker-shaped input, the sample and probe's ``y``
    with the shape mask on the mode axis ``N`` (the sample's jet axes untouched: their slots are coefficients), and
    probe's full weight likewise (its edge is always ``N``; the block weight has no edge and is not masked); a held
    variable with its table's masks (padding is not a value). The start values carry ones on the real slots of their end

**`HeldVariables`' docstring (`:885-888`).** The new words make `:885` 148 columns, so the paragraph is re-filled
from `:885` to its end (`:884` and the lines before it unchanged). Before:

    ``J^T`` of ``weight**2 c``: this is how the transposes compute ``J^T c`` (they pass no weight), ``K`` read off
    ``c``. Where jax is importable it is a registered pytree: the filled slots are the leaves, the set of filled slots
    is the static structure. It refuses ``==`` and is unhashable, as every array-carrying class of the library is:
    compare the slots you mean.

After:

    ``J^T`` of ``M c``, ``M = block_weight**2 * full_weight**2``: this is how the transposes compute ``J^T c`` (they
    pass no weight), ``K`` read off ``c``. Where jax is importable it is a registered pytree: the filled slots are the
    leaves, the set of filled slots is the static structure. It refuses ``==`` and is unhashable, as every
    array-carrying class of the library is: compare the slots you mean.

**`_check_stacks`' docstring (`:1111-1114`).** Today's `:1112` is already 151 columns; the new sentence is longer, so
the paragraph is re-filled from `:1111` to its end (`:1110` and before unchanged). Before:

    operand. ``y`` and the weight are checked by ``_check_data_space`` (each axis 1 or ``z``'s size: there a size
    of 1 is meant), the jet sizes by the checkers of :py:mod:`t3toolbox.backend.jets`. Its cost is about ``5d`` comparisons of short integer tuples per
    call, at trace time only under ``jit``. (A removable check, pending O-18: delete this function, its one call and
    its test class.)'''

After:

    operand. ``y`` and the two weights are checked by ``_check_y``, ``_check_full_weight`` and ``_check_block_weight``
    (where they allow a size of 1, it is meant), the jet sizes by the checkers of :py:mod:`t3toolbox.backend.jets`. Its
    cost is about ``5d`` comparisons of short integer tuples per call, at trace time only under ``jit``. (A removable
    check, pending O-18: delete this function, its one call and its test class.)'''

### 3.5 The engine's checkers (private; `_check_data_space`, `:1172-1199`, becomes three sharing one reader)

    def _data_space_arrays(setting, name, value, edges):
        '''The arrays of a data-space object (``y``, the full weight) and the shape each must have: for probe exactly
        ``d`` arrays (a tuple, a list, or one array whose first axis is the mode), each ``F + W + C`` and the mode
        edge (``N_i`` ragged, ``N`` packed); for apply one array ``F + W + C``, for entries ``W + C``; a tuple or a
        list for apply or entries raises. Structural, static.'''

    def _check_y(setting, value, edges):
        '''``y``: ``z``'s shape exactly, each ``C`` axis 1 or ``C``'s size; the ``d`` arrays of a probe ``y`` with one
        pattern of size-1 ``C`` axes. Without it ``z - y`` would right-align a ``y`` of another rank: a ``y`` with no
        ``C`` on a stacked model, with ``W`` of the size of ``C``, would be read along ``C`` with no error. A
        ``ValueError`` naming the mode and the shapes.'''

    def _check_full_weight(setting, value, edges):
        '''The full weight: ``z``'s shape, each ``W`` and ``C`` axis 1 or its size, the jet axes and the edge exact;
        the ``d`` arrays of a probe full weight with one pattern of size-1 ``W`` and ``C`` axes (they may differ only
        in the edge; the message names ``np.broadcast_to``). Never the stack of directions ``K``: the engine places
        it (``_with_K``). A ``ValueError``.'''

    def _check_block_weight(setting, block_weight):
        '''The block weight: one array of exactly the block shape, ``(d,) + F`` (probe), ``F`` (apply), ``()``
        (entries); a tuple or a list is a ``TypeError`` (it is one array on both layouts). A ``ValueError`` otherwise,
        naming the shape it has and the block shape.'''

### 3.6 `sampling_steps.py`: the whole steps' comment (`:909-913`)

Before:

    # A whole step takes the kind as a static too, a string: the probe kind's type of z is one array per mode with a mode
    # edge, the apply kind's one array with neither. A data-space object (y, the weight, r, Jp) is of the type of z: each
    # array of z's rank, each axis 1 or z's size (the full form; the engine checks y and the weight on entry). _modes gives
    # the arrays of a value of the type of z, each with its weight's array and the number of mode-edge axes after its
    # stacks; _with_K places the stack of directions K in a weight, which never carries it.

After (the first line unchanged):

    # A whole step takes the kind as a static too, a string: the probe kind's type of z is one array per mode with a mode
    # edge, the apply kind's one array with neither. A data-space object (y, the full weight, r, Jp) is of the type of z:
    # each array of z's rank, each axis z's size or, on a stack axis, 1 (the engine checks y and the weights on entry);
    # the block weight is one number per block, on the leading axes (the mode and the jet axes). _modes gives the arrays
    # of a value of the type of z, each with its block row, its full weight's array and the number of mode-edge axes
    # after its stacks; _with_K places the stack of directions K in the full weight, which never carries it (the block
    # weight needs no placement: K comes after W, behind its axes). Every product of a weight is jets._metric's.

### 3.7 `_modes`, `_with_K`, `_weighted_sum` (`sampling_steps.py:915-962`)

Headers: the note's §4.3, verbatim. The docstrings (`_modes` has none today; one line is added):

    def _modes(...):
        '''The arrays of a value of the type of ``z`` (one per mode for probe, packed or not), each with its row of the
        block weight (``block_weight[i]`` for probe, the table for apply, the number for entries; ``None`` for ones),
        its full weight's array (``None`` for ones) and the number of mode-edge axes after its stacks.'''

`_with_K`, before:

    '''The weight placed against a variable that carries the stack of directions ``K`` (``Jp`` and the adjoint it
    seeds): ``lens.K`` axes of size 1 inserted at index ``lead + m + len(W)``, ``lead`` 1 for a mode-leading array
    (a probe weight packed, or given as one array) and 0 for each array of a tuple or a list and for apply and
    entries. A weight is constant over the directions; ``K`` is the engine's to place, never the caller's.'''

After (lines 1, 3 and 4 change; line 2 is byte for byte):

    '''The full weight placed against a variable that carries the stack of directions ``K`` (``Jp`` and the adjoint it
    seeds): ``lens.K`` axes of size 1 inserted at index ``lead + m + len(W)``, ``lead`` 1 for a mode-leading array
    (a probe full weight packed, or given as one array) and 0 for each array of a tuple or a list and for apply and
    entries. A weight is constant over the directions; ``K`` is the engine's to place, never the caller's. The block
    weight is not placed: it sits on the leading axes, before ``W`` and ``K``.'''

`_weighted_sum`, before:

    '''``<value, M value>`` at ``gamma = 1``, summed over the modes, the slots, the samples and the mode edge, keeping
    the stacks after ``W`` (``[K] + C``). The metric is ``data_metric``, the library's one ``omega**2``.'''

After (the first line unchanged):

    '''``<value, M value>`` at ``gamma = 1``, summed over the modes, the slots, the samples and the mode edge, keeping
    the stacks after ``W`` (``[K] + C``). ``M = block_weight**2 * full_weight**2``, formed by ``jets._metric``, the
    library's one place for it.'''

Its return comment: `# sum of value * M value at gamma = 1 over F, W and the edge` (the note's §4.3).

### 3.8 The four steps

Each header: today's with `weight`'s row replaced by the two rows of the note's §4.3 (`block_weight: ... # one per
block: probe (d,)+F, apply F, entries (); None = ones`, `full_weight: ... # of the type of z, no K (placed here); None
= ones`; for `f_step` and `r_block_sumsq_step`, whose value has no `K`, the full weight's comment is `# of the type of
z; None = ones`). The column of the parameter names widens to `block_weight:` (14), and the four rows of each header
are re-aligned with it (a header that changes keeps no column of the old one: house form).

`Jp_norm_sq_step`, before / after (lines 1 and 2 change):

    '''The weighted sum of squares of the direction's output, ``<Jp, M Jp>`` with ``M`` the data metric at
    ``gamma = 1`` (``data_metric``), summed over the modes, the slots, the samples and the mode edge, keeping
    ``K + C`` (no half).'''

    '''The weighted sum of squares of the direction's output, ``<Jp, M Jp>`` with ``M = block_weight**2 *
    full_weight**2`` (the data metric at ``gamma = 1``), summed over the modes, the slots, the samples and the mode
    edge, keeping ``K + C`` (no half). The full weight is placed against ``K`` (``_with_K``); the block weight is not.'''

`w_tilde_step`, before:

    '''The seed of the adjoint: the data metric at ``gamma = 1``, ``data_metric(r, weight, None)``, then the turn,
    a flip of every jet axis. The probe kind's is one array per mode (packed in, packed out on the uniform layout);
    the apply kind's one number per sample and slot, which sits on the ones that close bond ``d``. Seeded by ``Jp``
    (``_Jp.w_tilde``), ``r`` carries ``K`` and the weight is placed against it (``_with_K``).'''

After (the formula is longer than the old call, so the paragraph is re-filled from its first line; the words of
today's lines 2 to 4 are kept, and every line is within 120 columns):

    '''The seed of the adjoint: the data metric at ``gamma = 1``, ``block_weight**2 * full_weight**2 * r``, then
    the turn, a flip of every jet axis. The probe kind's is one array per mode (packed in, packed out on the uniform
    layout); the apply kind's one number per sample and slot, which sits on the ones that close bond ``d``. Seeded by
    ``Jp`` (``_Jp.w_tilde``), ``r`` carries ``K`` and the full weight is placed against it (``_with_K``). The weights
    are applied before the turn: slot ``k`` of the seed is ``M r`` at slot ``order - k``.'''

`f_step`, before / after (the first line only):

    '''The misfit: ``1/2 <r, M r>`` with ``M`` the data metric at ``gamma = 1`` (``data_metric``), summed over the

    '''The misfit: ``1/2 <r, M r>`` with ``M = block_weight**2 * full_weight**2`` (``gamma = 1``), summed over the

`r_block_sumsq_step`, before / after (the first line only):

    '''``<r, M r>`` per block, with ``M`` the data metric at ``gamma = 1`` (``data_metric``): per mode and slot for

    '''``<r, M r>`` per block, with ``M = block_weight**2 * full_weight**2`` (``gamma = 1``): per mode and slot for

`r_step`: code unchanged; its `y` comment `# the data, of the type of z: each axis 1 or z's size (checked on entry)`
becomes `# the data, of the type of z: z's shape, C axes 1 or full (checked on entry)`; its docstring's second
sentence, before "``y`` has ``z``'s rank, each axis 1 or ``z``'s size, so ``z - y`` places it by position: a size of 1
is / the same datum along that axis (shared data on a stack has size-1 ``C`` axes).", after "``y`` has ``z``'s shape
but for ``C`` axes of 1, so ``z - y`` places it by position: data shared by a stack has size-1 ``C`` axes." (the two
lines re-filled; the first sentence unchanged).

### 3.9 `jets._metric` (new, private; the note's §4.3 header)

As built (after `K1_part2_REVIEW_r1.md` finding 1 and the orchestrator's ruling: the texts say what `_metric` is on
part 2's tree, where `data_metric` and the dual-jet pair still square the one old weight through `_omega_squared`; the
"one place" sentence comes back in the part that makes it true, §2.0 and §5). The header's comment is `# the data
metric of the two weights`, and the docstring:

    '''``gamma * (block_X**2 * full_X**2) * r_X`` for one array of ``r``: the data metric of the two weights, as the
    engine's steps apply it. ``block_X`` is the block weight's part for
    ``r_X`` (a mode's row ``F``, the whole table ``(d,) + F`` against a packed ``r_X``, the table ``F`` for apply, the
    number for entries), reshaped here onto ``r_X``'s leading axes (left-aligned: its axes are the first of
    ``r_X``'s, every axis after them 1); ``full_X`` has ``r_X``'s rank, each axis 1 or ``r_X``'s size, and is read
    by position. **The dtype:** the result's dtype is the lowest floating precision of ``r_X`` and every weight
    given (the absorbing rule; the default float when none is floating; on jax, capped at jax's own float); ``r_X``
    and each given weight are cast to it, and each square is formed in it; the product ``block**2 * full**2`` only
    when both are given; then ``* r_X``; ``gamma`` last, cast to that dtype (it does not raise it). ``None`` is ones
    for either weight and 1 for ``gamma``. It checks nothing: its caller checks (the engine, on entry). Values in a
    packed ``r_X``'s padding come back multiplied by the weights; masking them is the engine's.'''

(The first sentence's change leaves line 2 short, so that line 3 on stays as signed off; the "callers" sentence was
untrue on part 2's tree too, the public metrics being part 3's, and its re-fill takes its line and the next.)
`_omega_squared`'s docstring, its last line, before "of :py:func:`data_metric`, the one place the squared weight of the
full form is made.", after "of :py:func:`data_metric` and of the dual-jet pair, the square of the one weight of the
full form." (part 3 removes the pair, part 5 `data_metric` and with it `_omega_squared`).

### 3.10 The oracle's bridge (`backend/fitting.py:561`, `LeastSquaresOracle.query`)

Before:

```python
            args = dict(order=batch.order, y=batch.y, weight=batch.weight, variations=variations,
                        core_directions=core_directions, Vc=Vc, held=held)
```

After:

```python
            # K1's bridge between part 2 and part 4: the batch still has one weight, of the full form, and the engine
            # takes two; it goes to the engine as the full weight (part 4 gives the batch both fields and replaces it)
            args = dict(order=batch.order, y=batch.y, block_weight=None, full_weight=batch.weight,
                        variations=variations, core_directions=core_directions, Vc=Vc, held=held)
```

(The comment above it, "one set of arguments for the query and the call: ...", stays as it is, before the new one.)

### 3.11 What part 2 turns red, and why (as read from the code at `31e3d100`; the list itself is recorded by a run)

The engine's rule becomes stricter in three ways (a `y` exact but `C`; a full weight exact on `F` and the edge; a
block weight of the block shape), and the one library caller that passes a weight, the oracle, sends the batch's one
weight as the full weight. So red are the calls that reach the engine with a form the new rule refuses, and only
those: everything refused raises a `ValueError` at the engine's entry, never a wrong number (an apply or entries
`blocks_to_weight` output has only `F` and size-1 `W`/`C` axes, a legal full weight with today's metric bitwise).

1. **Every probe fit whose batch weight is `blocks_to_weight`'s output** (`(d,)+F+(1,)*len(W+C)+(1,)`: an edge of 1).
   Through the oracle: `tests/_fits.fit` and its callers with a probe block weight, `old_vocabulary` probe rows with a
   weight, every translated old-form probe call with `omega` (`t3toolbox/optimizers.py:217`, `:237` build it with
   `blocks_to_weight`).
2. **Every probe derivative fit, weighted or not**: with no weight `prepare_derivative_data` returns the `k!` table
   placed by `blocks_to_weight` (`jets.py:1178`, in `prepare_derivative_data`), mode-leading with an edge of 1. So `tests/_fits.derivative_fit`
   with `kind='probe'`, `old_vocabulary('probe_derivatives', ...)`, every translated `probe_derivatives` call in the
   tests (`TestTheTranslation`'s probe rows among them), and the probe rows of the derivative sweeps.
3. **Every test whose `y` has a size-1 `W` (or a structural size-1 axis) and reaches the engine**: through the oracle,
   `test_block_sums.TestSharedData`'s "shared by the samples" case (rewritten in part 4); and
   `test_block_sums.py::TestAgainstDenseSums::test_engine_and_oracle`, whose one subtest holds an engine call and the
   oracle's queries: its `y` forms "shared by W" and "edge 1" and its weights "per sample, a zero" (jet axes of 1) and
   "per block" (`blocks_to_weight`, an edge of 1 for probe) are refused from part 2. Part 2 rewrites its engine half,
   which is asserted first in the subtest; its oracle half, through the bridge, stays red until part 4 (the
   expected-red record shows it per subtest). Directly at the engine, nothing else after part 2's own rewrites.
4. **Hand-built full-form weights with a structural axis of 1** (round 2, finding 13), probe or apply, that reach the
   engine through the oracle: e.g. `tests/backend/test_optimizer_display.py:439` (`np.ones((1,) * m + (40, 1))`: a
   jet axis and an edge of 1),
   and any per-slot or per-mode weight written by hand in the oracle tests (`test_least_squares_oracle.py`,
   `test_oracle_data_space.py`, `test_block_sums.py`'s oracle half, `backend/test_curvature.py`,
   `test_uniform_curvature.py`, `test_sharing.py`, `test_fitting.py`): each is part 4's, and the run lists which.
5. **Engine calls in tests outside the note's part-2 list that pass `weight=`** would raise a `TypeError` (the keyword
   is gone). Measured at `31e3d100` (`grep` of `sampling_variables(`/`computed_names(` with `weight=` in `tests/`):
   besides the note's list, `tests/test_contractions_sharding.py` (2, `test_g_and_Kp_shard_over_W`) and
   `tests/test_sampling_graph.py` (2, `:462`, `:468`). **I add both to part 2's rewrite** (keyword only), so they are
   not red. No library module but the oracle passes a weight to the engine (`probing`, `apply`, `entries`,
   `ut3_sampling`, `utv_sampling` pass none).

Not red: unweighted fits of every kind but probe derivatives (the engine's arithmetic with no weight is unchanged);
apply and entries fits with a `blocks_to_weight` weight (legal full weights, the same numbers); every engine test
part 2 rewrites. Per the note, the red list is recorded per subtest from the `-v` log, each failing subtest classified
by its label, and part 4's green run is the first check of part 2's engine on the cases a red node hides.

---

## 4. Part 4: `pack_batch` and the module docstring of `uniform_fitting`

**Superseded by §8.2** (2026-12-01, part 4's prose round): this draft quotes a module docstring that is not today's
and lacks the full weight and the modes' refusal. Kept for the record.

`backend/uniform_fitting.py:4-11`, after:

    """Uniform-layer fitting: packing a least-squares batch for the uniform layout, and the minimal-rank reduction of
    a uniform start.

    :py:func:`pack_batch` (with :py:func:`pack_sample`) packs the loop-invariant sample and data of a
    :py:class:`~t3toolbox.backend.fitting.LeastSquaresBatch` ONCE, so the optimizers run fully packed -- no
    per-matvec pack/unpack: ``newton_cg(geom, oracle, pack_batch(batch, N), (x_sc[0], x_sc[1]))`` with a uniform
    geometry (:py:mod:`t3toolbox.backend.geometry`, ``from_point``). :py:func:`uniform_minimal` reduces a uniform start
    to minimal ranks, which the uniform manifold geometry requires.
    """

`pack_batch`'s docstring, after:

    """Pack a :py:class:`~t3toolbox.backend.fitting.LeastSquaresBatch` once for the uniform layout, by its kind and
    order: the input jets with ``pack_sample`` (each jet axis brought to its largest size across the modes by zero
    coefficients, which are data: an input jet is zero beyond its slots, O-45; the modes padded to ``N`` with zeros),
    and a probe ``y`` and full weight with :py:func:`~t3toolbox.backend.ut3_operations.pack_vectors`, the one packer
    (their arrays agree in everything but the edge). The entries index, the data and the full weight of apply and
    entries, the block weight, the scale and the drawn indices are not packed. ``N=None`` is the largest mode size
    of the sample. A batch whose members disagree in their mode sizes (the sample, ``y`` and the full weight of a
    mode), or an ``N`` below the largest, raises a ``ValueError``. A member already packed is kept as it is.

    >>> import numpy as np
    >>> from t3toolbox.backend.fitting import LeastSquaresBatch
    >>> from t3toolbox.backend.uniform_fitting import pack_batch
    >>> ww = [np.ones((2, 3, 4)), np.ones((1, 3, 5))]                 # jet sizes 2 and 1, W = (3,)
    >>> y = [np.zeros((3, 3, 4)), np.zeros((3, 3, 5))]                # F = (3,): order (2,)
    >>> packed = pack_batch(LeastSquaresBatch('probe', (2,), ww, y), 6)
    >>> print(packed.sample.shape, packed.y.shape)
    <to be pasted: (2, 2, 3, 6) (2, 3, 3, 6)>
    """

---

## 5. Part 5: the one-line references elsewhere

**Superseded by §9** (part 5's prose in full; §9.10 says what changed).

The fixed substitution in the transposes' docstrings (`tucker_tensor_train.py:3837-3839` and its siblings for apply
and entries; `uniform_tucker_tensor_train.py`; `manifold.py:765-772`, `:923-926`; `backend/probing.py:116-118` and the
apply and entries twins): "pass ``data_metric(r, weight, minibatch_scale)`` (or ``batch.data_metric(r)``), which is
``r`` itself with no weight and no scale" becomes "pass the kind's data metric, ``probe_data_metric(order, r,
block_weight, full_weight, minibatch_scale)`` (or ``batch.data_metric(r)``), which is ``r`` itself with no weights and
no scale"; "(the Gauss-Newton gradient ``J^T(M r)`` when ``c = data_metric(r, weight, minibatch_scale)``)" likewise.
The exact list of lines is the part's handover (a scan of `data_metric(` in prose); each changed line is shown there.

`t3toolbox/fitting.py:30-49`, the module docstring's list "Preparing data, and the jet helpers": "derivative data to
the library's Taylor coefficients: :py:func:`derivatives_to_taylor`, :py:func:`taylor_to_derivatives`,
:py:func:`derivative_block_weight_to_taylor`, and :py:func:`prepare_probe_derivative_data` /
:py:func:`prepare_apply_derivative_data`, which do the data, the validation data and the block weight in one call";
"the data metric: :py:func:`probe_data_metric`, :py:func:`apply_data_metric`, :py:func:`entries_data_metric`,
``gamma * block_weight**2 * full_weight**2 * r``, what a transpose is applied to for the gradient of a weighted fit (a
batch has it as the method ``batch.data_metric(r)``)"; the item on `blocks_to_weight` goes.

**Carried from part 2's review** (finding 1): when `data_metric` goes, `_metric`'s docstring regains its "one place"
sentence, "the data metric's one formula, the only place in the library where the weights are squared and
multiplied", unless part 3 wrote it already (§2.0). **Settled (part 3's prose round): part 3 writes it** (§2.0); part
5 only takes `data_metric` out of `_metric`'s "callers" sentence.

**Added by part 3's prose round** (the texts part 3 writes that name the one-weight functions, which part 5 deletes):
in `jets.py`'s module docstring, the data metric's bullet loses "; :py:func:`data_metric` is the metric of the
batch's one weight (below)" and the paragraph on the one-weight functions goes (part 4 will have reduced it, below);
in its paragraph "**``kind`` says ...**" :py:func:`prepare_derivative_data` leaves the list of the functions that
compute (kept by part 3 so that its lines stay); `prepare_derivative_data`, `derivative_weight_to_taylor_weight`,
`blocks_to_weight` and `data_metric` go with their docstrings. No other text written by part 3 names them (a grep of
`t3toolbox/` for the four names at part 5 confirms it).

---

## 6. Part 1: the dense reference (`backend/sampling_definitions.py`), in full

The functions keep their structure; the reference reads the two weights by its own code (no import of `jets`), and
its rule is the one of note §4.1 (no `C`, no `K`: `y` exact; the full weight's `F` and edge exact, its `W` axes 1 or
full; the block weight exact).

### 6.1 The module docstring

`:85-91`, before:

    **The seed, and the turn.** The data ``y`` and the residual ``r = z - y`` are of the type of ``z``, in forward
    order. The seed is the residual made into a dual jet: weighted, then turned, a flip of every jet axis,
    ``w_tilde[k] = weight[order - k]**2 * r[order - k]`` (``k`` a multi-index, the weight read at the same entry as the
    residual). As a polynomial in ``s`` the seed is
    ``sum_k w_tilde[k] s^k``, so ... Pass ``y`` (and ``weight``) for the seed
    of the residual, or ``w_tilde`` for a seed of your own; ``w_tilde`` wins where both are given.

After:

    **The seed, and the turn.** The data ``y`` and the residual ``r = z - y`` are of the type of ``z``, in forward
    order. The seed is the residual made into a dual jet: weighted, then turned, a flip of every jet axis,
    ``w_tilde[k] = b[order - k]**2 * f[order - k]**2 * r[order - k]`` (``k`` a multi-index; ``b`` the block weight's
    row of the mode, read at the slot; ``f`` the full weight, read at the same entry as the residual). As a polynomial
    in ``s`` the seed is ``sum_k w_tilde[k] s^k``, so ... Pass ``y`` (and the weights) for the seed of the residual, or
    ``w_tilde`` for a seed of your own; ``w_tilde`` wins where both are given.

`:108-115`, before:

    - ``y``: the data, of the type of ``z``: probe ``len=d``, ``elm_shape=F+W+(Ni,)``; apply ``F+W``; entries ``W``.
    - ``weight``: ``omega``, of the type of ``z`` too, entering squared; ``None`` is ones.

    ``y`` and the weight are **data-space objects**: of the type of ``z`` (for probe exactly ``d`` arrays, a tuple, a
    list, or one array whose first axis is the mode), each array of the rank of ``z``'s, each axis of size 1 or of
    ``z``'s size. A size of 1 means the same value along that axis: a weight per slot has size-1 sample and edge axes,
    one per sample size-1 jet and edge axes, one per entry ``z``'s shape. They are read by position, with no reshape, and
    any other form raises a ``ValueError`` (a weight of one value per mode and slot, ``(d,) + F``, is not of this type).

After:

    - ``y``: the data, exactly ``z``'s shape: probe ``len=d``, ``elm_shape=F+W+(Ni,)``; apply ``F+W``; entries ``W``.
    - ``block_weight``: one number per block, a mode at a slot (probe, ``shape=(d,)+F``), a slot (apply, ``F``) or all
      of the data (entries, ``()``), exactly that shape; it enters squared, on the leading axes (row ``i`` on the jet
      axes of mode ``i``). ``None`` is ones.
    - ``full_weight``: one number per measured number, of the type of ``z``, with ``z``'s shape except that each
      sample axis ``W`` may be 1 (the same for every sample); it enters squared, entry by entry. ``None`` is ones.

    ``y`` and the full weight are **data-space objects**, of the type of ``z``: for probe exactly ``d`` arrays (a
    tuple, a list, or one array whose first axis is the mode), each of the rank of ``z``'s array. ``y`` has ``z``'s
    shape exactly; the full weight has its jet axes and its mode edge exactly, its sample axes 1 or full. A size of 1
    elsewhere (a jet axis, the edge) raises a ``ValueError``: a weight per slot or per mode is a block weight. They are
    read by position, with no reshape. The two weights multiply: the misfit is ``1/2 sum b**2 f**2 r**2``.

### 6.2 `w_tilde`

The docstring's second paragraph, after:

    The seed is what the adjoint (tilde) variables are built on. With ``y`` given it is the residual ``r = z - y``
    made into a dual jet: weighted, then turned, a flip of every jet axis (``k`` a multi-index of the box ``F``),

        ``w_tilde[i][k] = b[i][order - k]**2 * f[i][order - k]**2 * r[i][order - k]``   (probe; no mode index for the
                                                                                     others; b a number for entries),

    the block weight ``b`` read at the slot, the full weight ``f`` at the same entry as the residual (positionally; a
    sample axis of 1 is constant).

    The turn is what makes its pairing with a jet the coefficient of the corner ``s_1^n_1 ... s_m^n_m`` of their
    product: ``sum_k w_tilde[order - k] * a[k] = sum_k b[k]**2 f[k]**2 r[k] a[k]``, the weighted inner product with
    the residual. With no jets there is nothing to turn. With ``w_tilde`` given, that seed is returned as it is.

The example, after (the frame, `ww`, `pp`, `line`, `y` as today):

    >>> block = 0.5 + rng.random((3, 3))                                   # (d,) + F: one number per mode and slot
    >>> args = dict(order=(2,), y=y, block_weight=block)
    >>> r1 = sdef.r('probe', frame, line, 1, **args)
    >>> w_tilde1 = sdef.w_tilde('probe', frame, line, 1, **args)
    >>> print(w_tilde1.shape)                                              # F + W + (N1,)
    <to be pasted: (3, 7, 5)>
    >>> print(bool(np.allclose(w_tilde1[0], block[1, 2] ** 2 * r1[2])))    # slot 0 holds order 2: turned
    <to be pasted: True>
    >>> print(bool(np.allclose(w_tilde1[2], block[1, 0] ** 2 * r1[0])))
    <to be pasted: True>

(`rng.random((3, 3))` draws the same nine numbers as today's `rng.random((3, 3, 1, 1))`, so the rest of the example's
stream is unchanged; the apply example after it, with no weight, is unchanged.)

### 6.3 The tilde variables' examples (`xi_tilde`, `mu_tilde`, `nu_tilde`, `eta_tilde`, `nu_L_tilde`, `eta_D_tilde`)

Each has `seed = dict(y=y, weight=0.5 + rng.random((3, 1, 1)))  # the seed of the residual z - y`, a weight per mode
(`(d,) + W + edge` of 1, illegal now). After:

    >>> seed = dict(y=y, block_weight=0.5 + rng.random(3))                 # the seed of z - y; one weight per mode

(the same three draws; the outputs are shapes and `True`, re-pasted from a run).

### 6.4 `JtJp` and `Jp_norm_sq`

`JtJp`'s first line, after: "``JtJp``: the Gauss-Newton product. ``Jp`` made into a seed (weighted by both weights,
then turned), and the transpose applied to it: ...". Its example's weight `0.5 + rng.random((3, 7, 1))` ("a weight per
mode and sample", an edge of 1, illegal now) becomes a full weight written out on the edge:

    >>> per_sample = 0.5 + rng.random((3, 7, 1))                          # one number per mode and sample ...
    >>> full = [np.broadcast_to(per_sample[i], (7, n)) for i, n in enumerate(N)]   # ... written out on the edge
    >>> p = dict(variations=(V, H), full_weight=full)

(the rest as today, outputs pasted). `Jp_norm_sq`'s first line: "``Jp_norm_sq``: ``<Jp, M Jp>`` with ``M = b**2
f**2``, the squared weighted norm of the direction's output, summed as ``f`` is (without the half)"; its example the
same rewrite, its check `sum(np.sum(full[i] ** 2 * Jp[i] ** 2) for i in range(3))`.

### 6.5 `f`

First line, after: "``f``: the misfit, ``1/2 <r, M r>`` with ``M = b**2 f**2``: half the sum, over the modes, the
orders, the samples and the mode edge, of the squared weighted residual, slot by slot. Needs ``y``." The example, after
(the setting as today):

    >>> full = [0.5 + rng.random((7, n)) for n in N]                      # the full weight: one per entry
    >>> r = sdef.r('probe', frame, ww, y=y)
    >>> f = sdef.f('probe', frame, ww, y=y, full_weight=full)
    >>> print(bool(np.allclose(f, 0.5 * sum(np.sum(full[i] ** 2 * r[i] ** 2) for i in range(3)))))
    <to be pasted: True>

    One value per mode is a block weight, ``(d,)`` with no jets. Given as a full weight with size-1 sample and edge
    axes it raises: the edge is part of the measurement, never 1:

    >>> per_mode = np.array([1.0, 2.0, 3.0])
    >>> sdef.f('probe', frame, ww, y=y, full_weight=per_mode.reshape(3, 1, 1))     # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: the full weight (mode 0) has shape (1, 1); ... the mode edge exactly ...
    >>> print(bool(np.allclose(sdef.f('probe', frame, ww, y=y, block_weight=per_mode),
    ...                        0.5 * sum(per_mode[i] ** 2 * np.sum(r[i] ** 2) for i in range(3)))))
    <to be pasted: True>

(The draw `rng.random(3)` of today's refused example goes; the reader sees the refusal of the old form and the right
form side by side.)

### 6.6 `r_block_sumsq`

First line, after: "``r_block_sumsq``: ``<r, M r>`` in each block, ``M = b**2 f**2``, the weighted sum of squares of
the residual (the sum of squares with no weight). A block is ... (as today)". The weighted example, after:

    Weighted, one full weight per sample (written out on the slots and the edge): a zero drops the sample from every
    block.

    >>> full = [np.ones((3, 7, n)) for n in N]                            # F + W + (Ni,)
    >>> for omega in full:
    ...     omega[:, 3, :] = 0.0
    >>> sums = sdef.r_block_sumsq('probe', frame, line, order=(2,), y=y, full_weight=full)
    >>> print(bool(np.allclose(sums[1, 2], np.sum(np.delete(r[1][2], 3, axis=0) ** 2))))
    <to be pasted: True>

    A block weight scales its block: ``block[i, k]**2`` times the block's sum.

    >>> block = 0.5 + rng.random((3, 3))
    >>> print(bool(np.allclose(sdef.r_block_sumsq('probe', frame, line, order=(2,), y=y, block_weight=block),
    ...                        block ** 2 * sdef.r_block_sumsq('probe', frame, line, order=(2,), y=y))))
    <to be pasted: True>

### 6.7 The private helpers (shown here because the reference is part 1's subject)

- `_check_data_space(what, i, shape, of_shape)` becomes `_check_data_space(what, i, shape, of_shape, may_be_one)`,
  `may_be_one` the positions (the sample axes) where a 1 is allowed (`()` for `y`); its docstring: "The rule of a
  data-space object (``y``, the full weight): the rank of ``z``'s array, each axis ``z``'s size, except at
  ``may_be_one`` (the full weight's sample axes), where 1 is allowed too. A structural ``ValueError`` otherwise."
- `_check_block_weight(S, block_weight)` (new): "The block weight's shape is the block shape exactly: ``(d,) + F``
  (probe), ``F`` (apply), ``()`` (entries); a sequence is refused (a ``TypeError``)."
- `_weight_squared(S, block_weight, full_weight, i, shape)`: "``b**2 f**2`` for one array of the type of ``z`` (mode
  ``i`` for probe): the block row of the mode (or the table, apply; the number, entries) reshaped onto the leading jet
  axes, times the full weight's square read by position. ``1.0`` for a factor that is ``None``. No reshape of the
  full weight."
- `_dual_jet(S, jet, block_weight, full_weight)` and `_the_seed(S, sample, y, block_weight, full_weight, w_tilde,
  name)`: the comments say "the weights" for "the weight".

---

## 7. The round-1 additions to the later parts' prose (listed, completed before each part)

- **Part 3, `check_data`'s docstring** (O3): one sentence after its rule: "It is the checker of ``y`` (and of a
  residual): a full weight, whose sample axes may be 1, is refused by it, and is checked by the batch's
  :py:meth:`~t3toolbox.backend.fitting.LeastSquaresBatch.check`." **Superseded by §2.5** (part 3's prose round): on
  part 3's tree the batch has one weight, checked by `check_weight`; §2.5's sentence says so, and part 4 rewrites it.
- **Part 4, the texts of part 3 that name `check_weight` or the batch's one weight** (added by part 3's prose round):
  in `jets.py`'s module docstring, the checkers' bullet (`check_weight` gone) and the paragraph "**The batch's one
  weight**", whose transitional sentence in bold ("Until the batch takes the two weights, a block weight reaches a fit
  only as that one weight ...") goes (the batch then has two weights: what is left is a sentence naming `data_metric`, `blocks_to_weight`,
  `derivative_weight_to_taylor_weight` and `prepare_derivative_data` as the functions of a weight of the type of
  ``z``, which part 5 deletes); `check_data`'s last sentence (the batch's full weight is checked by the batch's
  `check`, O3's original wording); `LeastSquaresBatch`'s class docstring and `check` (§2.7), with the two weights.
- **Part 4, `backend/optimizers.py:1849-1851` and `:2096-2098`** (finding r1-8): "``eps (|omega y| |omega r| +
  |f|)``" and "``ε·(‖ω⊙y‖·‖ω⊙r‖ + |f|)``" become "``eps (|y|_M |r|_M + |f|)``" and "``ε·(‖y‖_M·‖r‖_M + |f|)``", with
  "``|v|_M = <v, M v>^(1/2)``, the norm of the data metric" said once at the first; the 2026.5.0 floor's quotation
  keeps its old letters inside the quotation marks.
- **Part 4, the oracle's class docstring:** its sentence on `f_resolution` stays as is; nothing in it promises that
  the padding of `y` may hold `inf` (note §9).
  **Corrected in §8.1.9** (part 4's prose round): the sentence does not stay as is: its "a ``y`` shared by the
  samples counts once per sample" is false since part 2 (such a `y` is refused); the promise about `inf` is still
  not made.

---

## 8. Part 4: the fitting layer, and the translation that builds its batches (in full)

**Status (2026-12-01, the sixth implementer): in full, for review.** Every text of part 4, before and after, against
the working tree (part 3 built, under review; `HEAD` `e4845f98`). Line numbers are that tree's. Each "Before" is quoted
from the file (checked by `scratchpad/implementer6/check_section8.py`: every Before block occurs verbatim in its file,
every After line is within 120 columns); each "After" is true of the tree after part 4 and of nothing later: the forms
are today's (D1: a ragged batch is packed by `pack_batch`, a packed member is kept; the engine still packs a ragged
`y` or full weight on a uniform frame), the engine still masks by a product (K5's selection), and the oracle's two
data sums mask by selection from this part. The mathematics the texts state is checked by `k1/part4_check_math.py`
(dense loops; with the scratch prototype `scratchpad/implementer6/proto_fitting.py` of the oracle's new sums as its
argument it checks that too): 41 checks, 0 failed. Doctest outputs are marked "to be pasted"; where an output is
given beside the mark it was computed on the working tree with part 3's public functions, for the reviewer's
arithmetic, and the build's run is the record. Unchanged lines stay byte for byte; where a paragraph is re-filled the
section says from which line to which. Two After lines are 121 columns: both are today's lines, kept byte for byte
(`backend/fitting.py:116`, the field `y`; `jets.py:2307`, `_check_of_type_of_z`'s first docstring line).

What I corrected in the drafts of §1, §4 and §7 (read as their first reviewer) is at the end of each subsection and in
`K1_part4_PROSE_NOTE.md`. §4 is superseded by §8.2 below.

**Revised by the seventh implementer, the builder (2026-12-01), after the orchestrator's rulings on its reading**
(`K1_part4_BUILD_PLAN.md` §1; `K1_part4_PROSE_NOTE.md`, "The builder's reading, and the rulings on it"): §8.1.8 (the
helper checks the block weight too, and checks before it packs, through a rule core of `jets`), §8.1.9 (the terms
computed once), §8.4.5 (the rule core `jets._check_against_z`, new), §8.11 (b) and (c). Then review r1
(`K1_part4_PROSE_RESPONSE_r1.md`): §8.5.2 and §8.7 (no orphan line), §8.7's `_old_fit` (the `k!` table with no
weight), §8.11 (b) the output of the scan `k1/part4_sites.py`. Nothing else in §8 changed.

### 8.1 `t3toolbox/backend/fitting.py`

#### 8.1.1 The module docstring, line 5 (one word; the line is then exactly 120 columns)

Before (`t3toolbox/backend/fitting.py:5`):

```text
kind and jet shape (static), the sample, ``y``, the weight, the minibatch scale and the drawn indices; it checks itself
```

After:

```text
kind and jet shape (static), the sample, ``y``, the weights, the minibatch scale and the drawn indices; it checks itself
```

#### 8.1.2 The comment over `_flat_gather` (line 41, one word)

Before (`t3toolbox/backend/fitting.py:41`):

```text
# batch's `take` uses it for the sample (and, through `_take_W`, for y and the weight), wherever W sits in
```

After:

```text
# batch's `take` uses it for the sample (and, through `_take_W`, for y and the full weight), wherever W sits in
```

#### 8.1.3 `LeastSquaresBatch`: the class docstring, the fields, the constructor

The class docstring, before (`t3toolbox/backend/fitting.py:71-95`, its first part; the examples after it are kept):

```text
    """The measurements of a least-squares fit: their kind and jet shape, the sample, the data and the weight.

    A registered pytree: ``kind`` and ``order`` are static (jax ``aux_data``: a compiled program is for one kind and
    one jet shape, the same for every draw of a fit), every other field a leaf (``None`` allowed). Every field after
    ``y`` is keyword-only, so that no positional call puts a scale in a weight:
    ``LeastSquaresBatch('probe', (2,), ww, y, weight=omega)``.

    - ``kind``: ``'probe'``, ``'apply'`` or ``'entries'``; ``order``: the jet shape of the sample and the data, a
      tuple of nonnegative integers (``()`` for no jets; the entries kind takes ``()`` only). Both are checked when the
      batch is made, and ``order`` is kept as Python ints.
    - ``sample``: the input jets ``ww`` (probe, apply: ``len=d``, ``elm_shape=F_in_i+W+(Ni,)``, or packed
      ``(d,)+F_in+W+(N,)`` on the uniform layout, :py:func:`~t3toolbox.backend.uniform_fitting.pack_batch`), or the
      integer ``index`` ``(d,)+W`` (entries).
    - ``y`` and ``weight``: **of the type of** ``z``, with the model's stack of base points ``C``: probe
      ``F+W+C+(Ni,)`` per mode (a tuple or a list of ``d`` arrays, or one array whose first axis is the mode; packed
      ``(d,)+F+W+C+(N,)`` on the uniform layout), apply ``F+W+C``, entries ``W+C``. ``y`` has exactly that shape but
      that each ``C`` axis may be 1 (data shared by a stack). The weight has each axis 1 or that size, a size of 1
      meaning the same along the axis; the oracle passes it to the engine as the full weight, so its mode, jet and
      edge axes are full. ``weight=None`` is ones.
    - ``minibatch_scale``: ``gamma``, ``n / b`` on a batch drawn by :py:meth:`take`, ``None`` (one) on a full batch;
      ``drawn_indices``: the flat sample indices a draw took, relative to the batch it was taken from.

    The arrays are checked against a model by :py:meth:`check`, which the frontend calls where a batch enters, never by
    the oracle's ``query`` (the engine checks the rule of ``y`` and the weight on entry).
```

After (the first line changed, and line 76; the `y` bullet rewritten into two bullets from line 84 to line 89; the
last paragraph's second line changed; every other line as it is):

```text
    """The measurements of a least-squares fit: their kind and jet shape, the sample, the data and the two weights.

    A registered pytree: ``kind`` and ``order`` are static (jax ``aux_data``: a compiled program is for one kind and
    one jet shape, the same for every draw of a fit), every other field a leaf (``None`` allowed). Every field after
    ``y`` is keyword-only, so that no positional call puts a scale in a weight:
    ``LeastSquaresBatch('probe', (2,), ww, y, block_weight=b)``.

    - ``kind``: ``'probe'``, ``'apply'`` or ``'entries'``; ``order``: the jet shape of the sample and the data, a
      tuple of nonnegative integers (``()`` for no jets; the entries kind takes ``()`` only). Both are checked when the
      batch is made, and ``order`` is kept as Python ints.
    - ``sample``: the input jets ``ww`` (probe, apply: ``len=d``, ``elm_shape=F_in_i+W+(Ni,)``, or packed
      ``(d,)+F_in+W+(N,)`` on the uniform layout, :py:func:`~t3toolbox.backend.uniform_fitting.pack_batch`), or the
      integer ``index`` ``(d,)+W`` (entries).
    - ``y``: the data, exactly ``z``'s shape with the model's stack of base points ``C``: probe ``F+W+C+(Ni,)`` per
      mode (a tuple or a list of ``d`` arrays, or one array whose first axis is the mode; packed ``(d,)+F+W+C+(N,)``
      on the uniform layout), apply ``F+W+C``, entries ``W+C``. Only its ``C`` axes may be 1 (data shared by a stack);
      data the same for every sample are not a dataset.
    - ``block_weight``: one number per block, a mode at a slot (probe, ``(d,)+F``), a slot (apply, ``F``) or all of
      the data (entries, ``()``, a number), the same array on both layouts. ``full_weight``: one number per measured
      number, in ``y``'s form and of ``z``'s shape, each ``W`` and ``C`` axis 1 or full (a weight the same for every
      sample has ``W`` axes of 1), the mode, jet and edge axes exact. ``None`` is ones. They multiply: the data metric
      is ``M = gamma * block_weight**2 * full_weight**2`` (:py:meth:`data_metric`).
    - ``minibatch_scale``: ``gamma``, ``n / b`` on a batch drawn by :py:meth:`take`, ``None`` (one) on a full batch;
      ``drawn_indices``: the flat sample indices a draw took, relative to the batch it was taken from.

    The arrays are checked against a model by :py:meth:`check`, which the frontend calls where a batch enters, never by
    the oracle's ``query`` (the engine, and the oracle's own sums of the data, check the rule of ``y`` and the
    weights).
```

The examples (`:96-111`) are unchanged in text; their outputs are re-pasted from the build's run (`apply () 10`; the
`TypeError` line).

The fields and the constructor, before (`t3toolbox/backend/fitting.py:113-132`):

```text
    kind:             str                                        # 'probe' | 'apply' | 'entries'; static (aux_data)
    order:            typ.Tuple[int, ...]                        # the jet shape, Python ints; entries (); static
    sample:           typ.Any                                    # P_in_i⊗V_i (the input jets ww) | index^d (entries)
    y:                typ.Any = None                             # Y*: probe len=d, F+W+C+(Ni,); apply F+W+C; entries W+C
    weight:           typ.Any = None                             # omega, of the type of z likewise; None = ones

    minibatch_scale:  typ.Optional[typ.Union[float, NDArray]] = None   # gamma: n / b on a drawn batch; None = 1
    drawn_indices:    typ.Optional[NDArray] = None                     # int, (batch_size,): the draw, flat over W

    def __init__(
            self,
            kind:             str,                               # 'probe' | 'apply' | 'entries'
            order:            typ.Tuple[int, ...],               # a tuple of nonnegative ints; entries: ()
            sample:           typ.Any,
            y:                typ.Any = None,
            *,
            weight:           typ.Any = None,
            minibatch_scale:  typ.Optional[typ.Union[float, NDArray]] = None,
            drawn_indices:    typ.Optional[NDArray] = None,
    ) -> None:
```

After (the plan's order of the fields; the blank line is where the keyword-only fields start, as the constructor's
`*`: the four of the first group are positional, the four of the second keyword-only, and each group has its own
comment column):

```text
    kind:             str                                        # 'probe' | 'apply' | 'entries'; static (aux_data)
    order:            typ.Tuple[int, ...]                        # the jet shape, Python ints; entries (); static
    sample:           typ.Any                                    # P_in_i⊗V_i (the input jets ww) | index^d (entries)
    y:                typ.Any = None                             # Y*: probe len=d, F+W+C+(Ni,); apply F+W+C; entries W+C

    block_weight:     typ.Optional[typ.Union[NDArray, float]] = None   # probe (d,)+F, apply F, entries (); None = ones
    full_weight:      typ.Any = None                                   # z's shape, W and C axes 1 or full; None = ones
    minibatch_scale:  typ.Optional[typ.Union[float, NDArray]] = None   # gamma: n / b on a drawn batch; None = 1
    drawn_indices:    typ.Optional[NDArray] = None                     # int, (batch_size,): the draw, flat over W

    def __init__(
            self,
            kind:             str,                               # 'probe' | 'apply' | 'entries'
            order:            typ.Tuple[int, ...],               # a tuple of nonnegative ints; entries: ()
            sample:           typ.Any,
            y:                typ.Any = None,
            *,
            block_weight:     typ.Optional[typ.Union[NDArray, float]] = None,
            full_weight:      typ.Any = None,
            minibatch_scale:  typ.Optional[typ.Union[float, NDArray]] = None,
            drawn_indices:    typ.Optional[NDArray] = None,
    ) -> None:
```

The constructor's `TypeError` for a kind that is not a string names the call form: `'LeastSquaresBatch(kind, order,
sample, y, *, block_weight=..., full_weight=..., minibatch_scale=..., drawn_indices=...)'` in place of `weight=...`
(`:135`; the message's lines re-split so that each stays within 120 columns). The loop that sets the fields (`:143-145`)
names the two weights in `weight`'s place. `_BATCH_LEAVES` (`:280`) becomes `('sample', 'y', 'block_weight',
'full_weight', 'minibatch_scale', 'drawn_indices')`; the registration (`:282-286`) is unchanged in text.

`typ.Any` in these headers, each with its reason: `sample` (input jets in two forms, or the entries index), `y` and
`full_weight` (a per-mode object in two forms, or one array for apply and entries: K2's `PerSite`); `block_weight` is
precise (an array, or a number for entries, as the engine's annotation since part 3).

#### 8.1.4 `LeastSquaresBatch.data_metric`

Before (`t3toolbox/backend/fitting.py:152-174`):

```text
    def data_metric(
            self,
            r:  typ.Any,        # Y*, of the type of z (no K), on this batch's samples
    ) -> typ.Any:               # M r: Y, minibatch_scale * weight**2 * r elementwise, r's structure
        """The data metric of this batch: :py:func:`~t3toolbox.backend.jets.data_metric` with the batch's own weight
        and minibatch scale, ``data_metric(r, self.weight, self.minibatch_scale)``. The call that cannot forget the
        scale of a drawn batch.

        The weight must be of the type of ``z`` (each axis 1 or ``z``'s size), the form
        :py:func:`~t3toolbox.backend.jets.blocks_to_weight` makes. A batch whose weight is one value per block,
        ``(d,) + F``, ``F`` or ``()``, is not of that type, and raises here by rank, except where the two forms
        coincide (an apply or entries batch with no sample or stack axes).

        >>> import numpy as np
        >>> from t3toolbox.backend.fitting import LeastSquaresBatch
        >>> from t3toolbox.backend.jets import blocks_to_weight
        >>> y = np.ones((3, 4))                                             # apply: F + W, F = (3,), W = (4,)
        >>> batch = LeastSquaresBatch('apply', (2,), None, y, minibatch_scale=0.5,
        ...                           weight=blocks_to_weight('apply', (2,), np.array([1.0, 2.0, 3.0]), y))
        >>> print(batch.data_metric(y)[:, 0].tolist())                     # 0.5 * weight**2 * r
        [0.5, 2.0, 4.5]
        """
        return jets.data_metric(r, self.weight, self.minibatch_scale)
```

After (the header's return comment; the docstring whole; the body):

```text
    def data_metric(
            self,
            r:  typ.Any,        # Y*, of the type of z (no K), on this batch's samples
    ) -> typ.Any:               # M r: Y, gamma * block_weight**2 * full_weight**2 * r, in r's form
        """The data metric of this batch, ``M r = gamma * block_weight**2 * full_weight**2 * r``: the metric of its kind
        (:py:func:`~t3toolbox.backend.jets.probe_data_metric`, ``apply_data_metric`` or ``entries_data_metric``) with
        the batch's order, its two weights and its minibatch scale. The call that cannot forget the scale of a drawn
        batch. ``r`` is checked as the metric checks it (the batch's full weight has no ``K`` axis, so an ``r`` with a
        stack of directions raises when the batch has a full weight; the block weight needs none).

        >>> import numpy as np
        >>> from t3toolbox.backend.fitting import LeastSquaresBatch
        >>> y = np.ones((3, 4))                                             # apply: F + W, F = (3,), W = (4,)
        >>> batch = LeastSquaresBatch('apply', (2,), None, y, block_weight=np.array([1.0, 2.0, 3.0]),
        ...                           minibatch_scale=0.5)
        >>> print(batch.data_metric(y)[:, 0].tolist())                     # 0.5 * block_weight**2 * r, slot by slot
        <to be pasted: [0.5, 2.0, 4.5]>

        The two weights multiply. A full weight of one value per sample has the apply kind's jet axis exact:

        >>> per_sample = np.broadcast_to(np.array([2.0, 1.0, 1.0, 1.0]), (3, 4))   # F + W: sample 0 weighs 2
        >>> both = LeastSquaresBatch('apply', (2,), None, y, block_weight=np.array([1.0, 2.0, 3.0]),
        ...                          full_weight=per_sample)
        >>> print(both.data_metric(y)[:, 0].tolist(), both.data_metric(y)[:, 1].tolist())
        <to be pasted: [4.0, 16.0, 36.0] [1.0, 4.0, 9.0]>
        """
        if self.kind == 'entries':
            return jets.entries_data_metric(r, self.block_weight, self.full_weight, self.minibatch_scale)
        metric = jets.probe_data_metric if self.kind == 'probe' else jets.apply_data_metric
        return metric(self.order, r, self.block_weight, self.full_weight, self.minibatch_scale)
```

(The body is shown because the docstring describes it; its form is the build's.)

#### 8.1.5 `LeastSquaresBatch.check`

Before (`t3toolbox/backend/fitting.py:182-203`):

```text
        '''Check this batch structurally against a model's mode sizes ``shape`` and stack ``stack_shape``, on its
        ragged form (check before packing): the sample against the jet shape and ``shape``
        (:py:func:`~t3toolbox.backend.jets.check_sample`), ``y`` against the sample and the model's stack, ``z``'s
        shape exactly but that each ``C`` axis may be 1 (``check_data``), and the weight, each axis 1 or ``z``'s size
        (``check_weight``); raise a ``ValueError`` naming what is wrong. Data of a stacked model checked without its
        ``stack_shape`` fail by rank. A checker: the oracle's ``query`` does not call it; the frontend does, where a
        batch enters.

        >>> import numpy as np
        >>> from t3toolbox.backend.fitting import LeastSquaresBatch
        >>> ww = [np.ones((10, N)) for N in (4, 5, 6)]                            # W = (10,)
        >>> LeastSquaresBatch('apply', (), ww, np.zeros((10, 1))).check((4, 5, 6), stack_shape=(2,))   # y for C = (2,)
        >>> LeastSquaresBatch('apply', (), ww, np.zeros((10, 3))).check((4, 5, 6), stack_shape=(2,))
        ... # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
            ...
        ValueError: the data y of the apply kind has shape (10, 3); it is of the type of z, ...
        '''
        jets.check_sample(self.kind, self.order, self.sample, shape)
        if self.y is not None:
            jets.check_data(self.kind, self.order, self.sample, self.y, stack_shape)
        jets.check_weight(self.kind, self.order, self.sample, self.weight, stack_shape)
```

After (the first three lines unchanged; the rest of the first paragraph re-filled from `:185`; the first two
examples unchanged; two examples added):

```text
        '''Check this batch structurally against a model's mode sizes ``shape`` and stack ``stack_shape``, on its
        ragged form (check before packing): the sample against the jet shape and ``shape``
        (:py:func:`~t3toolbox.backend.jets.check_sample`), ``y`` against the sample and the model's stack, ``z``'s
        shape exactly but that each ``C`` axis may be 1 (``check_data``); the full weight ``z``'s shape but that each
        ``W`` and each ``C`` axis may be 1, the ``d`` arrays of a probe full weight with one pattern of them; the block
        weight exactly the block shape, ``(d,) + F``, ``F`` or ``()`` (a tuple or a list is a ``TypeError``). Raise a
        ``ValueError`` naming what is wrong. The ranks are exact, so neither ``y`` nor a weight carries the stack of
        directions ``K``, and data of a stacked model checked without its ``stack_shape`` fail by rank. A checker: the
        oracle's ``query`` does not call it; the frontend does, where a batch enters.

        >>> import numpy as np
        >>> from t3toolbox.backend.fitting import LeastSquaresBatch
        >>> ww = [np.ones((10, N)) for N in (4, 5, 6)]                            # W = (10,)
        >>> LeastSquaresBatch('apply', (), ww, np.zeros((10, 1))).check((4, 5, 6), stack_shape=(2,))   # y for C = (2,)
        >>> LeastSquaresBatch('apply', (), ww, np.zeros((10, 3))).check((4, 5, 6), stack_shape=(2,))
        ... # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
            ...
        ValueError: the data y of the apply kind has shape (10, 3); it is of the type of z, ...

        A full weight the same for every sample, one per base point; and a block weight of another shape:

        >>> batch = LeastSquaresBatch('apply', (), ww, np.zeros((10, 1)), block_weight=2.0, full_weight=np.ones((1, 2)))
        >>> batch.check((4, 5, 6), stack_shape=(2,))
        >>> LeastSquaresBatch('apply', (), ww, np.zeros((10, 1)), block_weight=np.ones(10)).check((4, 5, 6), (2,))
        ... # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
            ...
        ValueError: <to be pasted: LeastSquaresBatch.check: the block weight has shape (10,); ...>
        '''
```

What it calls (for the build): `jets.check_sample`; `jets.check_data` for `y`; for the full weight the private
`jets._check_of_type_of_z(kind, order, sample, full_weight, stack_shape, 'the full weight', size_one=('W', 'C'))` (§8.4.5);
for the block weight the private `jets._read_block_weight(block_weight, (len(shape),) + F (probe) | F | (), kind, order,
'LeastSquaresBatch.check')`, which already gives the `TypeError` and the `ValueError` above. No function named
`check_*` of `jets` is called besides the two public checkers (`tests/test_jets.py`'s structural pin names them).

#### 8.1.6 `LeastSquaresBatch.take`

Before (`t3toolbox/backend/fitting.py:238-259`, the second paragraph and the second group of examples):

```text
        The data ``y`` and the weight are of the type of ``z``, each axis 1 or ``z``'s size, and are drawn alike: an
        object whose every ``W`` axis is 1 (the same for every sample) keeps one axis of 1 in their place, with no
        gather; any other is broadcast to the batch's ``W``, flattened and gathered at ``indices``. So a weight per
        sample is drawn with its samples, and a weight per slot stays one per slot.

        >>> import dataclasses as dc
        >>> import numpy as np
        >>> from t3toolbox.backend.fitting import LeastSquaresBatch
        >>> batch = LeastSquaresBatch('apply', (), [np.ones((10, N)) for N in (4, 5, 6)], np.zeros(10))
        >>> sub = batch.take(np.array([0, 3]))
        >>> print(sub.y.shape, sub.minibatch_scale, sub.drawn_indices)
        (2,) 5.0 [0 3]
        >>> print(dc.replace(sub, minibatch_scale=None).minibatch_scale)          # a plain subset
        None

        A weight per sample is drawn with the samples; one constant over the samples keeps its axis of 1:

        >>> per_sample = dc.replace(batch, weight=np.arange(10.0))
        >>> print(per_sample.take(np.array([0, 3])).weight)
        [0. 3.]
        >>> print(dc.replace(batch, weight=np.full((1,), 2.0)).take(np.array([0, 3])).weight)
        [2.]
```

After (the first paragraph, `:232-236`, unchanged; the second paragraph rewritten; the first group of examples
unchanged; the second group on the full weight, with the block weight added):

```text
        ``y`` is exactly ``z``'s shape on ``W``, and is gathered at ``indices``. The full weight is drawn like ``y``, or
        kept as it is when every one of its ``W`` axes is 1 (the same for every sample: one axis of 1 in their place,
        no gather); a full weight with some ``W`` axes of 1 is broadcast to the batch's ``W`` first. The block weight
        is constant over the samples and passes through unchanged. So a weight per sample is drawn with its samples,
        and a weight per slot stays one per slot. An object with fewer axes than the sample stack needs raises.

        >>> import dataclasses as dc
        >>> import numpy as np
        >>> from t3toolbox.backend.fitting import LeastSquaresBatch
        >>> batch = LeastSquaresBatch('apply', (), [np.ones((10, N)) for N in (4, 5, 6)], np.zeros(10))
        >>> sub = batch.take(np.array([0, 3]))
        >>> print(sub.y.shape, sub.minibatch_scale, sub.drawn_indices)
        (2,) 5.0 [0 3]
        >>> print(dc.replace(sub, minibatch_scale=None).minibatch_scale)          # a plain subset
        None

        A full weight per sample is drawn with the samples; one constant over the samples keeps its axis of 1; the
        block weight passes through:

        >>> per_sample = dc.replace(batch, full_weight=np.arange(10.0))
        >>> print(per_sample.take(np.array([0, 3])).full_weight)
        <to be pasted: [0. 3.]>
        >>> print(dc.replace(batch, full_weight=np.full((1,), 2.0)).take(np.array([0, 3])).full_weight)
        <to be pasted: [2.]>
        >>> print(dc.replace(batch, block_weight=0.5).take(np.array([0, 3])).block_weight)
        <to be pasted: 0.5>
```

The body: `y = _take_data_space(..., self.y, indices, 'the data y')`, `full = _take_data_space(..., self.full_weight,
indices, 'the full weight')`, and `LeastSquaresBatch(self.kind, self.order, sample, y, block_weight=self.block_weight,
full_weight=full, minibatch_scale=scale, drawn_indices=indices)`. `_take_W` and `_take_data_space` are unchanged in
code; in their texts "the weight" becomes "the full weight" (`:415` the comment of `what`, `:417` the docstring's first
words "One array of ``y`` or the full weight, drawn", `:436` and `:439` the comments, `:441` "``y`` or the full weight
of a drawn batch"), each on its own line, no re-fill.

#### 8.1.7 `_stack_of_frame`'s last sentence (`:334`)

Before (`t3toolbox/backend/fitting.py:334`):

```text
    The data and the weight cannot give it: shared by the stack, they have size-1 ``C`` axes.'''
```

After:

```text
    The data and the full weight cannot give it: shared by the stack, they have size-1 ``C`` axes.'''
```

#### 8.1.8 The oracle's two data sums: one private helper in place of four

`_arrays_of`, `_y_times_metric_y`, `_y_metric_y` and `_y_block_metric_y` (`:311-327`, `:341-407`) are deleted. In
their place, after `_stack_of_frame`, one private helper whose docstring is its definition (note §4.8, with the two
precisions of decision P4-3, ruled accepted and not optional: its own check of the shapes, one rule enforced where the
object is read, since a query that wants only `y_block_sumsq` never reaches the engine; and the packing of a ragged
object on a uniform frame, as the engine does until K5; and the builder's two, ruled accepted and not optional: the
block weight is checked too, by the engine's reader `jets._read_block_weight`, and `y` and the full weight by the rule
core `jets._check_against_z` (§8.4.5) against shapes read off the frame, before anything is packed):

```text
def _y_metric_y_terms(
        batch:  LeastSquaresBatch,          # its kind, order, y (not None), block_weight and full_weight
        frame:  typ.Tuple,                  # a manifold frame or a corewise point: its layout, its N_i and its N
        W:      typ.Tuple[int, ...],        # the sample stack, read off the sample
        C:      typ.Tuple[int, ...],        # the stack of base points (_stack_of_frame)
) -> typ.List[NDArray]:                     # y * M y at gamma = 1, at z's shape: one array per mode for a probe y on a
                                            #   ragged frame; else one: packed (d,)+F+W+C+(N,) with zero padding, apply
                                            #   F+W+C, entries W+C
    '''``y * M y`` at ``gamma = 1``, entry by entry at ``z``'s shape: the terms of the oracle's two sums of the data,
    ``<y, M y>`` per element of ``C`` and ``y_block_sumsq`` per block. ``M`` is the batch's data metric with its two
    weights, by :py:func:`~t3toolbox.backend.jets._metric` (the scale is ``query``'s, applied once to the sums).

    ``y``, the full weight and the block weight are first checked by the engine's rule, before anything is packed:
    ``y`` of ``z``'s shape but that each ``C`` axis may be 1, the full weight of ``z``'s shape but that each ``W`` and
    each ``C`` axis may be 1 (:py:func:`~t3toolbox.backend.jets._check_against_z`, against shapes read off the frame:
    on a ragged frame every probe object mode by mode against ``N_i``, a mode-leading array included, as the engine
    reads it; on a uniform frame a ragged object mode by mode against ``N_i``, a packed one whole against
    ``(d,) + F + W + C + (N,)``); the block weight of exactly the block shape,
    ``(d,) + F``, ``F`` or ``()`` (:py:func:`~t3toolbox.backend.jets._read_block_weight`, ``d`` the frame's). A
    ``ValueError`` (a ``TypeError`` for a block weight given as a tuple or a list), so that a sum the engine is not
    asked for (``y_block_sumsq`` alone) neither broadcasts a size-1 sample or structural axis nor places a block
    weight of another shape. Then ``y`` and the full weight are broadcast to ``z``'s shape, so a ``y`` shared by the
    stack counts in every element's sum, as in ``f``.

    On a ragged frame, mode by mode (a tuple, a list, or one array read along its first axis): one product per mode,
    ``F + W + C + (N_i,)``. On a uniform frame, one array: a ragged ``y`` or full weight, once checked, is packed
    (``pack_if_ragged``, as the engine does; a later slice ends it), then both are masked by selection on the last
    axis with the frame's mode sizes, ``where(mask, x, 0)`` with the zero of ``x``'s dtype, so nothing of their
    padding is read, then one product, ``(d,) + F + W + C + (N,)``, its padding zero. Apply and entries: one array,
    as on both layouts. The block weight sits on the leading axes, never masked. The dtype is ``y``'s times the
    metric's (as before part 4).'''
```

The two reductions are in `query` (§8.1.9): `<y, M y>` is the sum of each term over every axis but the `C` group,
added over the list; `y_block_sumsq` is each term summed over its `W`, `C` and edge axes, the `d` per-mode results
stacked for a probe `y` on a ragged frame (`(d,) + F`), the one result otherwise (`(d,) + F` packed, `F`, `()`). One
product and one reduction on a packed `y`; no loop over the modes on the uniform layer (plan §1.6). The `C` group is
found from the end of each term (the axes before the edge for probe, the last for apply and entries), whatever its
form: on the ragged layer these are the axes today's code sums, so the sums stay bitwise. The terms are computed once
when both sums are wanted.

#### 8.1.9 `LeastSquaresOracle`: the class docstring and `query`

The first paragraph, before (`t3toolbox/backend/fitting.py:452-454`):

```text
    """The least-squares oracle: ``f = 1/2 <M r, r>`` with ``r = z(x) - y`` and ``M`` the batch's data metric
    (:py:meth:`LeastSquaresBatch.data_metric`, ``minibatch_scale * weight**2`` elementwise), and what an optimizer asks
    of it at a frame, through one call of the engine.
```

After (`:453-454` re-filled):

```text
    """The least-squares oracle: ``f = 1/2 <M r, r>`` with ``r = z(x) - y`` and ``M`` the batch's data metric
    (:py:meth:`LeastSquaresBatch.data_metric`, ``gamma * block_weight**2 * full_weight**2``), and what an optimizer
    asks of it at a frame, through one call of the engine.
```

The `f_resolution` sentence, before (`t3toolbox/backend/fitting.py:466-469`):

```text
    the plain vectors at the drawn samples. ``f_resolution`` is ``eps * (sqrt(<y, M y>) * sqrt(2 f) + |f|)``, ``eps``
    of ``f``'s dtype: a bound on the rounding of ``f``, per element of ``C`` like ``f``, with ``<y, M y>`` summed over
    every entry of ``z`` (``y`` broadcast to ``z``'s shape, so a ``y`` shared by the samples counts once per sample, as
    ``f`` does). It needs the batch's ``y`` even when ``f`` comes from a held ``r`` (a ``ValueError`` otherwise).
```

After (`:468-469` changed: a `y` shared by the samples is refused from part 2 on; the one size-1 axis left is `C`):

```text
    the plain vectors at the drawn samples. ``f_resolution`` is ``eps * (sqrt(<y, M y>) * sqrt(2 f) + |f|)``, ``eps``
    of ``f``'s dtype: a bound on the rounding of ``f``, per element of ``C`` like ``f``, with ``<y, M y>`` summed over
    every entry of ``z`` (``y`` broadcast to ``z``'s shape, so a ``y`` shared by the stack counts in every element's
    sum, as in ``f``). It needs the batch's ``y`` even when ``f`` comes from a held ``r`` (a ``ValueError`` otherwise).
```

The block sums, before (`t3toolbox/backend/fitting.py:474-478`):

```text
    Both carry the scale, so their ratio, ``‖omega⊙r_b‖² / ‖omega⊙y_b‖²``, does not depend on it; with no weight they
    are sums of squares. On a drawn batch they estimate the full batch's without bias, as ``f`` does; a ``y`` and a
    weight that are the same for every sample (``W`` axes of 1, kept as one axis of 1 by
    :py:meth:`LeastSquaresBatch.take`) give the full batch's ``y_block_sumsq`` exactly. Each batch's sums use that
    batch's own weight: a validation batch with another weight (or none) gives the ratio under that weight.
```

After (`:474-478` rewritten; the clause on a `y` the same for every sample goes with that `y`; the last three lines
are new):

```text
    Both carry the scale and the block weight, one number per block, so their ratio per block depends on neither (a
    block weighted zero gives ``0 / 0``); with no weight they are sums of squares. On a drawn batch they estimate the
    full batch's without bias, as ``f`` does. Each batch's sums use that batch's own weights: a validation batch with
    another full weight (or none) gives the ratio under that full weight. On a uniform frame the oracle's own sums of
    the data (``y_block_sumsq``, and the ``<y, M y>`` of ``f_resolution``) mask a packed ``y`` and full weight by
    selection; what the engine computes (``f``, ``r_block_sumsq``, ...) the engine masks, by a product.
```

The examples (`:491-521`) construct no weight: unchanged, outputs re-pasted.

`query`: its signature and its one-line docstring are unchanged. The two comment lines of part 2's bridge (`:562-563`)
go, and the arguments read the batch's two fields:

Before (`t3toolbox/backend/fitting.py:562-565`):

```text
            # K1's bridge between part 2 and part 4: the batch still has one weight, of the full form, and the engine
            # takes two; it goes to the engine as the full weight (part 4 gives the batch both fields and replaces it)
            args = dict(order=batch.order, y=batch.y, block_weight=None, full_weight=batch.weight,
                        variations=variations, core_directions=core_directions, Vc=Vc, held=held)
```

After:

```text
            args = dict(order=batch.order, y=batch.y, block_weight=batch.block_weight, full_weight=batch.full_weight,
                        variations=variations, core_directions=core_directions, Vc=Vc, held=held)
```

The two sums (`:572-588`) call `_y_metric_y_terms(batch, frame, batch._W(), _stack_of_frame(frame))` once, when either
is wanted, and reduce its terms as §8.1.8 says; `f_resolution`'s dispatch reads `(f, batch.y, batch.block_weight,
batch.full_weight)`; the messages of the two `ValueError`s for a `y` of `None` are unchanged.

**What I changed in the drafts of §1.2 to §1.7, and why:**
- §1.2 (the class docstring): the draft dropped the probe forms of `y` (a tuple, a list, a mode-leading array, packed
  on the uniform layout), which are still true (D1), and its last paragraph dropped "never by the oracle's ``query``";
  both kept. "the same array on both layers" is "layouts" (the library's word for ragged and uniform). The full
  weight's bullet says "in ``y``'s form" and that the mode, jet and edge axes are exact (the draft said only "each `W`
  and `C` axis 1 or full"). The fields' layout and the constructor were not drafted.
- §1.3 (`data_metric`): the draft is kept; an example of the two weights multiplying is added, and the method's
  return comment and the `K` caveat (a batch's full weight has no `K` axis).
- §1.4 (`check`): the draft did not have the modes' one pattern for a full weight, the `TypeError` of a block weight in
  a container, or "no `K`" (note §4.7); added, with two examples of the weights.
- §1.5 (`take`): the draft said "``y`` (exact on ``W``) and a full weight with a full ``W`` axis are broadcast": `y` is
  gathered, not broadcast; and M-arc decision 18's raise is stated (note §4.9).
- §1.7 (the oracle's class docstring) and §7's last item: "its sentence on `f_resolution` stays as is" is wrong: that
  sentence says a `y` shared by the samples counts once per sample, false since part 2 (refused); and the block sums'
  paragraph says a `y` the same for every sample gives `y_block_sumsq` exactly, false since then too. Both rewritten.
  The ratio's independence of the block weight is new (it is constant on its block: `k1/part4_check_math.py` 1).

### 8.2 `t3toolbox/backend/uniform_fitting.py` (supersedes §4)

#### 8.2.1 The module docstring, line 7 (one name)

Before (`t3toolbox/backend/uniform_fitting.py:7`):

```text
:py:func:`pack_batch` (with :py:func:`pack_sample` and :py:func:`pack_data`) packs the loop-invariant sample and data
```

After:

```text
:py:func:`pack_batch` (with :py:func:`pack_sample` and ``pack_vectors``) packs the loop-invariant sample and data
```

#### 8.2.2 The comment over the packers (`:32-34`, re-filled; `:31` and `:35-37` unchanged)

Before (`t3toolbox/backend/uniform_fitting.py:32-34`):

```text
# Packing a batch. Packs the LOOP-INVARIANT sample + data ONCE (the input jets to the supercore mode width N; the
# probe observed data d-list -> a packed (d,)+F+W+(N,) array), so the backend LocalModel/optimizers run FULLY PACKED
# -- no per-matvec pack/unpack (the whole point of the uniform layer). apply/entries scalar data + the entries
```

After:

```text
# Packing a batch. Packs the LOOP-INVARIANT sample + data ONCE (the input jets to the supercore mode width N; the
# probe y and full weight, d-lists -> packed (d,)+F+W+C+(N,) arrays), so the backend LocalModel/optimizers run FULLY
# PACKED -- no per-matvec pack/unpack (the whole point of the uniform layer). apply/entries data, the block weight +
# the entries
```

(The fourth line is short so that `:35`, "integer index need no packing. The optimizer's state is ...", stays byte for
byte.)

#### 8.2.3 `pack_data` is deleted, with `'pack_data'` in `__all__` (`:26`)

Its one library caller was `pack_batch`; its doctest goes with it. `ut3_operations._pack_data_space` (`:211-240`) is
deleted with it (its callers were `pack_data` and, until part 2, the engine; a grep of `t3toolbox/` finds no other).

#### 8.2.4 `pack_batch`

Before (`t3toolbox/backend/uniform_fitting.py:94-115`):

```text
def pack_batch(
        batch:  'bfit.LeastSquaresBatch',           # ragged (or already packed: kept)
        N:      typ.Optional[int] = None,           # the packed mode width; None = the largest mode size of the sample
) -> 'bfit.LeastSquaresBatch':                      # the sample's vectors and the probe data packed to N
    """Pack a :py:class:`~t3toolbox.backend.fitting.LeastSquaresBatch` once for the uniform layout, by its kind and
    jet shape: the input jets with ``pack_if_ragged(sample, N, len_P=len(order))``, which brings each jet axis to its
    largest size across the modes by writing zero coefficients (data, not padding: an input jet is zero beyond its
    slots, O-45), and the probe data ``y`` and weight with :py:func:`pack_data`, the one rule for a data-space object
    (each to ``(d,)+F+W+C+(e,)``, an edge of 1 kept). The entries ``index`` and the data and weight of apply and entries
    are not packed; the scale and the drawn indices pass through. A packed sample, ``y`` or weight is kept as it is.
    ``N=None`` is the largest mode size of a ragged sample (an entries batch is not padded, and a packed sample keeps
    its own width).

    >>> import numpy as np
    >>> from t3toolbox.backend.fitting import LeastSquaresBatch
    >>> from t3toolbox.backend.uniform_fitting import pack_batch
    >>> ww = [np.ones((2, 3, 4)), np.ones((1, 3, 5))]                 # jet sizes 2 and 1, W = (3,)
    >>> y = [np.zeros((3, 3, 4)), np.zeros((3, 3, 5))]                # F = (3,): order (2,)
    >>> packed = pack_batch(LeastSquaresBatch('probe', (2,), ww, y), 6)
    >>> print(packed.sample.shape, packed.y.shape)
    (2, 2, 3, 6) (2, 3, 3, 6)
    """
```

After (the header's return comment; the docstring's first three lines unchanged, the rest of its first paragraph
re-filled from `:101`; a paragraph of refusals; the example with a full weight and a refusal):

```text
def pack_batch(
        batch:  'bfit.LeastSquaresBatch',           # ragged (or already packed: kept)
        N:      typ.Optional[int] = None,           # the packed mode width; None = the largest mode size of the sample
) -> 'bfit.LeastSquaresBatch':                      # the sample of probe and apply, a probe y and full weight packed
    """Pack a :py:class:`~t3toolbox.backend.fitting.LeastSquaresBatch` once for the uniform layout, by its kind and
    jet shape: the input jets with ``pack_if_ragged(sample, N, len_P=len(order))``, which brings each jet axis to its
    largest size across the modes by writing zero coefficients (data, not padding: an input jet is zero beyond its
    slots, O-45), and a probe ``y`` and full weight with :py:func:`~t3toolbox.backend.ut3_operations.pack_vectors`,
    the one packer (the ``d`` arrays of a probe object agree in everything but the edge), each to
    ``(d,)+F+W+C+(N,)`` with zero padding. The entries ``index``, the data and the full weight of apply and entries
    (one array, no edge), the block weight (the same array on both layouts), the scale and the drawn indices are not
    packed. A packed sample, ``y`` or full weight is kept as it is. ``N=None`` is the largest mode size of a ragged
    sample (an entries batch is not padded, and a packed sample keeps its own width).

    **What raises**, a ``ValueError`` before anything is packed, naming the object and the mode: a probe batch whose
    ragged members disagree in their mode sizes (the last axis of the sample's, ``y``'s and the full weight's arrays,
    mode by mode, and their number), whose widths the padding would lose; the ``d`` arrays of a probe ``y`` or full
    weight that differ in anything but the edge (write the shared axes out with ``np.broadcast_to``); an ``N`` below
    the largest mode size of a ragged member.

    >>> import numpy as np
    >>> from t3toolbox.backend.fitting import LeastSquaresBatch
    >>> from t3toolbox.backend.uniform_fitting import pack_batch
    >>> ww = [np.ones((2, 3, 4)), np.ones((1, 3, 5))]                 # jet sizes 2 and 1, W = (3,)
    >>> y = [np.zeros((3, 3, 4)), np.zeros((3, 3, 5))]                # F = (3,): order (2,)
    >>> full = [np.ones((3, 1, 4)), np.ones((3, 1, 5))]               # one per coordinate, the same for every sample
    >>> packed = pack_batch(LeastSquaresBatch('probe', (2,), ww, y, full_weight=full), 6)
    >>> print(packed.sample.shape, packed.y.shape, packed.full_weight.shape)
    <to be pasted: (2, 2, 3, 6) (2, 3, 3, 6) (2, 3, 1, 6)>

    Data whose mode sizes are not the sample's are refused (packed, they could not be told apart from valid data):

    >>> pack_batch(LeastSquaresBatch('probe', (2,), ww, [np.zeros((3, 3, 4)), np.zeros((3, 3, 6))]))
    ... # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: <to be pasted: pack_batch: y (mode 1) has the mode size 6, where the sample has 5 ...>
    """
```

The body (for the build): `N=None` reads the largest last axis of a ragged sample (a packed sample's own `N`); the
three refusals for the probe kind, in that order, before any packing (the mode sizes compared as the tuples
`tuple(int(np.shape(a)[-1]) for a in member)` of each ragged member; the modes' agreement by the shapes but the last
axis, with the message naming `np.broadcast_to` and saying which object, `y` or `the full weight`); for probe and
apply, `N` against the largest mode size of each ragged member; then `pack_sample(kind, order, sample, N)` (until K5),
`ut3_operations.pack_if_ragged(y, N)` and `ut3_operations.pack_if_ragged(full_weight, N)` for the probe kind (a packed
member kept), `dc.replace(batch, sample=..., y=..., full_weight=...)`. `pack_vectors`' own error
(`ut3_operations.py:165-167`) is then never reached from `pack_batch` for `y` and the full weight.

`typ.Any`: none in the header (the batch is the backend class).

**What I changed in §4's draft, and why:** the draft quoted the module docstring at `:4-11` in a wrapping that is not
today's (today's `:7-11` names `pack_data` and wraps differently), and re-wrote lines that need not change: one name
changes now. Its `pack_batch` had neither the full weight in the example nor the modes' agreement among the refusals
(note §4.10, the second bullet), and its first lines were not today's.

### 8.3 `t3toolbox/backend/ut3_operations.py`

`_pack_data_space` (`:211-240`) is deleted, with its docstring. No other text of the module names it (`pack_vectors`'
docstring and `pack_if_ragged`'s do not). `pack_vectors`' "The pad fill is zeros, and must stay FINITE: masking works
by multiplication" stays: it is still true of the library's uniform layer outside the oracle's two sums.

### 8.4 `t3toolbox/backend/jets.py`: what part 4 makes false

#### 8.4.1 The module docstring's first line and its "five groups"

Before (`t3toolbox/backend/jets.py:5-6`):

```text
"""Jets of the sampling outputs: the dual jet, derivative data, the input jets, and the checkers of a sample, its data
and its weight.
```

After:

```text
"""Jets of the sampling outputs: the dual jet, derivative data, the input jets, and the checkers of a sample and its
data.
```

Before (`t3toolbox/backend/jets.py:42`):

```text
  :py:func:`entries_data_metric`; :py:func:`data_metric` is the metric of the batch's one weight (below).
```

After:

```text
  :py:func:`entries_data_metric`; :py:func:`data_metric` is the metric of one weight of the type of ``z`` (below).
```

Before (`t3toolbox/backend/jets.py:58-59`):

```text
- **Checkers.** :py:func:`check_sample`, :py:func:`check_data` and :py:func:`check_weight` raise a ``ValueError``
  that names what is wrong with the form or the shape of a sample, its data or its weight. They are checkers, not
```

After (`:60-62` unchanged):

```text
- **Checkers.** :py:func:`check_sample` and :py:func:`check_data` raise a ``ValueError`` that names what is wrong
  with the form or the shape of a sample or its data (the batch's weights: its ``check``). They are checkers, not
```

#### 8.4.2 The paragraph "**The batch's one weight**" (`:85-92`), reduced

Before (`t3toolbox/backend/jets.py:85-92`):

```text
**The batch's one weight.** A :py:class:`~t3toolbox.backend.fitting.LeastSquaresBatch` carries one weight, of the type
of ``z`` with each axis 1 or ``z``'s size, which the oracle passes to the engine as the full weight (so a size-1 mode,
jet or edge axis is refused there). The functions of that weight are :py:func:`data_metric` (its metric,
``gamma * weight**2 * r`` elementwise, with no ``kind``) and, taking ``kind``, :py:func:`blocks_to_weight` (a weight
from one value per block), :py:func:`derivative_weight_to_taylor_weight`, :py:func:`prepare_derivative_data` and
:py:func:`check_weight`. **Until the batch takes the two weights, a block weight reaches a fit only as that one
weight**: placed by :py:func:`blocks_to_weight` for the apply and entries kinds, and written out to ``z``'s shape for
probe (``blocks_to_weight``'s probe weight has an edge of 1, which the engine refuses).
```

After (rewritten whole: its first sentence and its transitional sentence are false once the batch has two fields):

```text
**The functions of one weight of the type of** ``z`` (each axis 1 or ``z``'s size): :py:func:`data_metric` (its
metric, ``gamma * weight**2 * r`` elementwise, with no ``kind``) and, taking ``kind``, :py:func:`blocks_to_weight`
(such a weight from one value per block), :py:func:`derivative_weight_to_taylor_weight` and
:py:func:`prepare_derivative_data`. A :py:class:`~t3toolbox.backend.fitting.LeastSquaresBatch` takes the two weights
above, a block weight as it is; a weight of this one form is a full weight only where its mode, jet and edge axes are
full (the probe weight of :py:func:`blocks_to_weight`, with an edge of 1, is not).
```

(Part 5 deletes this paragraph with the four functions, §5.)

#### 8.4.3 `__all__`'s comment and entry

`'check_weight'` goes from `__all__` (`:223`); the comment `# The checkers of a sample, its data and its weight`
(`:220`) becomes `# The checkers of a sample and its data` (§2.6 kept it for part 3; part 4 makes it false).

#### 8.4.4 `data_metric`'s two sentences that part 4 makes false

Before (`t3toolbox/backend/jets.py:1150-1151`):

```text
    for instance; a transpose applies no weight of its own. On a batch the method
    :py:meth:`~t3toolbox.backend.fitting.LeastSquaresBatch.data_metric` passes the batch's own weight and scale.
```

After (`:1150` unchanged; `:1151` re-split, one line added at the paragraph's end):

```text
    for instance; a transpose applies no weight of its own. On a batch the method
    :py:meth:`~t3toolbox.backend.fitting.LeastSquaresBatch.data_metric` applies the metric of the batch's kind with its
    two weights and its scale (:py:func:`probe_data_metric` and its siblings), not this function.
```

Before (`t3toolbox/backend/jets.py:1252-1257`, an example whose checker part 4 deletes):

```text
    The checker catches it on the ragged form, before packing (:py:func:`check_weight`):

    >>> jets.check_weight('probe', (), ragged, wrong)                    # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: the weight of the probe kind has exactly d = 2 arrays, one per mode: ...
```

After:

```text
    The metric of the probe kind, which knows the mode axis, refuses it (:py:func:`probe_data_metric`):

    >>> jets.probe_data_metric((), r, None, wrong, None)                 # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: <to be pasted: probe_data_metric: the full weight has shape (1, 1, 4), against (2, 1, 4): ...>
```

(The refusal was run on the working tree: `probe_data_metric: the full weight has shape (1, 1, 4), against (2, 1, 4):
it has their rank, the mode axis, the jet axes and the edge exact, ...`.)

#### 8.4.5 The checkers: `check_weight` deleted, `_check_of_type_of_z` on the full weight

`check_weight` (`:2455-2535`) is deleted with its docstring and examples. `check_sample`'s See Also (`:2246-2250`)
and `check_data`'s (`:2407-2410`) lose the line `    check_weight`.

`check_data`'s last sentence, before (`t3toolbox/backend/jets.py:2384-2385`):

```text
    on entry). It is the checker of ``y`` and of a residual, not of a weight, whose ``W`` axes may be 1: the batch's
    weight is checked by :py:func:`check_weight`.
```

After (`:2384` unchanged; O3's own wording, §7):

```text
    on entry). It is the checker of ``y`` and of a residual, not of a weight, whose ``W`` axes may be 1: the batch's
    full weight is checked by the batch's :py:meth:`~t3toolbox.backend.fitting.LeastSquaresBatch.check`.
```

`_check_of_type_of_z` loses its `exact` switch: its other value (each axis 1 or `z`'s size) was `check_weight`'s rule,
and an index (which stacks may be 1) replaces it. Before (`t3toolbox/backend/jets.py:2297-2311`):

```text
def _check_of_type_of_z(
        kind:         str,
        order:        typ.Tuple[int, ...],  # read
        sample:       typ.Any,              # a good sample
        value:        typ.Any,              # y or a weight: probe len=d or a mode-leading array; else one array
        stack_shape:  typ.Tuple[int, ...],  # C
        what:         str,                  # 'the data y' or 'the weight', for the messages
        exact:        bool = False,         # True (y): z's shape but for C axes of 1, one C pattern; False (the
                                            #   weight): each axis 1 or z's size
) -> None:
    '''The rule of a data-space object, against ``z``'s shape read from the sample and the stack: for ``'probe'`` exactly
    ``d`` arrays (a tuple, a list, or one array whose first axis is the mode, of length exactly ``d``), each of shape
    ``F + W + C + (N_i,)``; for ``'apply'`` one array ``F + W + C``, for ``'entries'`` ``W + C``. ``exact`` (``y``):
    that shape exactly but that each ``C`` axis may be 1, the ``d`` arrays of probe data with one pattern of size-1
    ``C`` axes; not ``exact`` (the weight): each axis 1 or that size.'''
```

After (the first two docstring lines unchanged):

```text
def _check_of_type_of_z(
        kind:         str,
        order:        typ.Tuple[int, ...],  # read
        sample:       typ.Any,              # a good sample
        value:        typ.Any,              # y or the full weight: probe len=d or a mode-leading array; else one array
        stack_shape:  typ.Tuple[int, ...],  # C
        what:         str,                  # 'the data y' or 'the full weight', for the messages
        size_one:     typ.Tuple[str, ...],  # the stacks whose axes may be 1: ('C',) for y, ('W', 'C') the full weight
) -> None:
    '''The rule of a data-space object, against ``z``'s shape read from the sample and the stack: for ``'probe'`` exactly
    ``d`` arrays (a tuple, a list, or one array whose first axis is the mode, of length exactly ``d``), each of shape
    ``F + W + C + (N_i,)``; for ``'apply'`` one array ``F + W + C``, for ``'entries'`` ``W + C``. That shape exactly,
    but that each axis of the stacks named in ``size_one`` may be 1 (``y``: ``C``; the full weight: ``W`` and ``C``);
    the ``d`` arrays of a probe object with one pattern of those size-1 axes, the refusal naming ``np.broadcast_to``.'''
```

`check_data` calls it with `size_one=('C',)`; the batch's `check` with `('W', 'C')`. **Messages the tests match on,
kept** (ruling 4 of part 3): `y`'s "the data y", "(mode %d) has shape", "of the type of z", and the rule's words for
`y`. The full weight's messages say "the full weight" and its rule, "exactly that shape, but that each W and each C
axis may be 1 (the same for every sample, or for every model of a stack); never the stack of directions K", and its
pattern refusal names `W` and `C` and `np.broadcast_to`.

`typ.Any`: `sample` and `value` stay (a sample in two forms, or the index; a per-mode object in two forms).

**The rule core (new, private; the builder's reading, ruled accepted).** `_check_of_type_of_z` keeps the signature and
the docstring above and becomes the reader of `z`'s shapes off the sample: it reads `F`, `W`, `C` and each `N_i`, and
calls the core below with `d` shapes (probe) or one (apply, entries), the axes of the named stacks, and its messages'
`describe`. The oracle's helper (§8.1.8) calls the same core with shapes read off the frame. The count of a probe
object's arrays, the rule and the modes' one pattern move into the core with their messages (the words above kept).
After `_check_of_type_of_z`:

```text
def _check_against_z(
        kind:      str,                     # 'probe' | 'apply' | 'entries', for the messages
        value:     typ.Any,                 # y or the full weight: probe len=d, or one array; else one array

        expected:  typ.Union[typ.Tuple[int, ...], typ.Sequence[typ.Tuple[int, ...]]],   # z's shape: one (read whole),
                                                                                         #   or d, one per probe mode

        loose:     typ.Tuple[int, ...],     # the axes of each shape that may be 1: those of the stacks in size_one
        size_one:  typ.Tuple[str, ...],     # those stacks: ('C',) for y, ('W', 'C') for the full weight
        what:      str,                     # 'the data y' or 'the full weight', for the messages
        describe:  str,                     # what z's shape is made of, '(F = ..., W = ..., C = ...)'
) -> None:
    '''The rule of a data-space object, ``y`` or the full weight, against ``z``'s shape: its one statement for the
    checkers (:py:func:`check_data`, through :py:func:`_check_of_type_of_z`, and the batch's ``check``) and for the
    oracle's own sums of the data, which read ``y`` and the full weight without the engine.

    **Each array has exactly the shape of** ``z`` **there, its rank included, but that an axis of a stack named in**
    ``size_one`` **may be 1.** The stacks, ``W`` (the samples) and ``C`` (the base points), are collections of
    independent instances, and a size of 1 there means the same for every instance; the structural axes (the mode,
    the jet slots, the edge) are the parts of one measurement and are never broadcast. ``y`` names ``C`` only (data
    the same for every sample are not a dataset); the full weight names ``W`` and ``C``. The rank is exact, so neither
    carries the stack of directions ``K``. The ``d`` arrays of a probe object read mode by mode have one pattern of
    size-1 axes, so that they pack into one array (the refusal names ``np.broadcast_to``).

    ``expected`` says how ``value`` is read: one shape, ``value`` one array read whole (apply; entries; a probe object
    packed for a uniform frame, against ``(d,) + F + W + C + (N,)``); ``d`` shapes, a probe object read mode by mode (a
    tuple or a list of exactly ``d`` arrays, or one array along its first axis, of length exactly ``d``), each mode
    against its own edge. The caller reads the shapes, off the sample (:py:func:`_check_of_type_of_z`) or off the
    frame (the oracle). A ``ValueError`` naming the mode and the shapes. The engine states the same rule for itself,
    in its own words, in ``sampling_variables._check_y`` and ``_check_full_weight``.'''
```

(The middle group of the signature is `expected` alone, by the signature style's rule for a type of another length.)
`typ.Any`: `value` (a per-mode object in two forms, or one array); `expected` is precise. No public name: the
`check_*` pin of `tests/test_jets.py` reads public names only, and no backend module calls a function named `check`.

#### 8.4.6 `_metric`'s callers

Before (`t3toolbox/backend/jets.py:942-945`):

```text
    for either weight and 1 for ``gamma``. It checks nothing: its callers check (the engine on entry; the metrics,
    the dual-jet converters, whose divisor is ``_metric`` of ones, the diagonal of ``M``, and :py:func:`data_metric`
    of this module). Values in a packed ``r_X``'s padding come back multiplied by the weights; masking them is the
    engine's.'''
```

After (`:942-943` unchanged; `:944-945` re-filled):

```text
    for either weight and 1 for ``gamma``. It checks nothing: its callers check (the engine on entry; the metrics,
    the dual-jet converters, whose divisor is ``_metric`` of ones, the diagonal of ``M``, and :py:func:`data_metric`
    of this module; the oracle's two sums of the data). Values in a packed ``r_X``'s padding come back multiplied by
    the weights; masking them is the caller's (the engine's, by a product; the oracle's, by selection).'''
```

**What I changed in §7's part-4 item:** it said the paragraph's reduced text names the four functions "as the
functions of a weight of the type of ``z``" and that `check_data`'s last sentence takes O3's wording; both done. It did
not list `data_metric`'s two sentences (8.4.4: one names `check_weight` in a doctest, which would fail), the module's
first line, the data-metric bullet, `__all__`'s comment, `_metric`'s callers, or `_check_of_type_of_z`; added.

### 8.5 `t3toolbox/backend/optimizers.py`

#### 8.5.1 The `Oracle` protocol: no change

Its text (`:181-210`) names the batch's optional members and the default draw's exception (part 0), and says the block
sums are `<r, M r>` and `<y, M y>`, "weighted and scaled like ``f``": all true after part 4. No sentence names the
weight. `flat_draw` and `_require_draw` (`:628-656`): no change.

#### 8.5.2 `ω` said once, and the objective's resolution in the metric's norm (finding r1-8, §7)

`ω` elsewhere in the module (`Pi J^T omega^2 r`, `M = gamma * omega**2`, `Π 𝒥ᵀ ω² r`, `½‖ω⊙r‖²`) reads with
`ω = block_weight * full_weight` (the glossary's `M = γ diag(ω²)`), true after part 4, and stays (decision P4-6,
ruled accepted; the glossary's notation is P19's). It is said once, where the module states `M` in `omega` (the
backend `LocalModel`'s docstring):

Before (`t3toolbox/backend/optimizers.py:306-307`):

```text
    * **Gauss-Newton** (``hessian='gauss_newton'``, the default): ``hvp(p) = Pi J^T M J Pi p (+ H_R p)``, the
      oracle's ``JtJp`` at ``Pi p``, projected (``M`` the batch's data metric, ``gamma * omega**2``).
```

After (`:306` unchanged; `:307` split):

```text
    * **Gauss-Newton** (``hessian='gauss_newton'``, the default): ``hvp(p) = Pi J^T M J Pi p (+ H_R p)``, the
      oracle's ``JtJp`` at ``Pi p``, projected (``M`` the batch's data metric, ``gamma * omega**2``; in this module
      ``omega`` is the product of the batch's two weights, ``block_weight * full_weight``).
```

The resolution is different: it is `eps (|y|_M |r|_M + |f|)` with `M` carrying the
scale, which the `ω` form does not say; finding r1-8 asked for the metric's norm, at its places.

Before (`t3toolbox/backend/optimizers.py:1811`):

```text
_TR_RESOLUTION_FACTOR = 10     # objective_floor iff |pred| ≤ this·ε·(‖ω⊙y‖·‖ω⊙r‖ + |f|)  (rejection only)
```

After (the same width: `(rejection only)` keeps the column of the line below):

```text
_TR_RESOLUTION_FACTOR = 10     # objective_floor iff |pred| ≤ this·ε·(‖y‖_M·‖r‖_M + |f|)  (rejection only)
```

Before (`t3toolbox/backend/optimizers.py:1862-1868`):

```text
    The misfit's part is the oracle's optional ``f_resolution`` (for least squares the cancellation error of
    ``1/2 |S(x) - y|^2``, ``eps (|omega y| |omega r| + |f|)``, scaled on a drawn batch), queried here at the model's
    frame with its ``held``; the regularizer adds ``eps |rho|`` (the oracle's covers the misfit only; together they are
    the 2026.5.0 floor ``eps (|omega y| |omega r| + |f + rho|)``). An oracle without ``f_resolution``: ``eps |f|`` and
    ``eps |rho|``. ``eps`` is read off the dtype of the model's ``f`` (TARGET_DECISIONS 8.4). The resolution is a scale
    estimate, so either route's ``|r|`` serves: the frame route's here sizes the point-route values the acceptance
    compares (D9) as well."""
```

After (`:1862` unchanged; `:1863` rewritten and the paragraph re-filled from it to its end, `:1868`, the end of the
docstring, so that no short line is left mid-paragraph (review r1, finding 5); the 2026.5.0 floor's quotation keeps
its old letters):

```text
    The misfit's part is the oracle's optional ``f_resolution`` (for least squares the cancellation error of
    ``1/2 <r, M r>``, ``eps (|y|_M |r|_M + |f|)`` with ``|v|_M = <v, M v>^(1/2)``, ``M`` with a draw's scale), queried
    here at the model's frame with its ``held``; the regularizer adds ``eps |rho|`` (the oracle's covers the misfit
    only; together they are the 2026.5.0 floor ``eps (|omega y| |omega r| + |f + rho|)``). An oracle without
    ``f_resolution``: ``eps |f|`` and ``eps |rho|``. ``eps`` is read off the dtype of the model's ``f``
    (TARGET_DECISIONS 8.4). The resolution is a scale estimate, so either route's ``|r|`` serves: the frame route's here
    sizes the point-route values the acceptance compares (D9) as well."""
```

Before (`t3toolbox/backend/optimizers.py:2082`):

```text
    two errors are both at the objective's rounding level, ``1000·ε·(‖ω⊙y‖·‖ω⊙r‖ + |f|)`` (the trust region's floor
```

After (the same width):

```text
    two errors are both at the objective's rounding level, ``1000·ε·(‖y‖_M·‖r‖_M + |f|)`` (the trust region's floor
```

Before (`t3toolbox/backend/optimizers.py:2111-2112`):

```text
      objective's floating-point resolution, ``|pred| ≤ 10·(f_resolution + ε|ρ|)`` with ``f_resolution`` the oracle's
      (for least squares ``ε·(‖ω⊙y‖·‖ω⊙r‖ + |f|)``; ``ε|f|`` for an oracle without it) and ``ε`` the machine epsilon
```

After (`:2111` unchanged; `:2112` split, the second line short so that `:2113` stays):

```text
      objective's floating-point resolution, ``|pred| ≤ 10·(f_resolution + ε|ρ|)`` with ``f_resolution`` the oracle's
      (for least squares ``ε·(‖y‖_M·‖r‖_M + |f|)``, ``‖v‖_M = ⟨v, M v⟩^½`` the norm of the data metric, scale
      included; ``ε|f|`` for an oracle without it) and ``ε`` the machine epsilon
```

#### 8.5.3 `_prepare_jit_inputs` (`:726`, one word)

Before (`t3toolbox/backend/optimizers.py:726`):

```text
    float32), so we ``jnp.asarray`` ``x0`` and every array of the ``batch`` (any pytree: its sample, data and weight)
```

After:

```text
    float32), so we ``jnp.asarray`` ``x0`` and every array of the ``batch`` (any pytree: its sample, data and weights)
```

### 8.6 `t3toolbox/backend/optimizer_display.py`

The module docstring, before (`t3toolbox/backend/optimizer_display.py:29-30`):

```text
per-block recovery error under the fit's own weight. A draw's scale is in both sums and cancels; a weight constant
within each block cancels too (the plain ``‖r_b‖ / ‖y_b‖``); a sample weighted zero counts in neither. The errors have
```

After (`:29-30` re-filled into three lines ending where `:30` ends, so that `:31` stays):

```text
per-block recovery error under the fit's own weights. A draw's scale is in both sums and cancels, and so does the block
weight, one number per block (a block weighted zero shows ``—``); a full weight constant within each block cancels too
(the plain ``‖r_b‖ / ‖y_b‖``); a sample weighted zero counts in neither. The errors have
```

`make_newton_display`, before (`t3toolbox/backend/optimizer_display.py:573-576`):

```text
    recovery error under the weight, a draw's scale cancelling (a weight constant within each block cancels too: the
    plain ``‖r_b‖ / ‖y_b‖``). **Each table is under its own batch's weight**: the validation cells use ``val_batch``'s
    weight, so give ``val_batch`` a weight of the same form as ``batch``'s, or the two halves of a ``train|val`` cell
    are different quantities (a weighted ratio beside an unweighted one, say). A ``val_batch`` of another kind or jet
```

After (`:572` and `:577` unchanged; `:573-576` re-filled, ending where `:576` ends):

```text
    recovery error under the weights, a draw's scale and the block weight cancelling (a full weight constant within
    each block cancels too: the plain ``‖r_b‖ / ‖y_b‖``). **Each table is under its own batch's weights**: the
    validation cells use ``val_batch``'s full weight, so give ``val_batch`` a full weight of the same form as
    ``batch``'s, or the two halves of a ``train|val`` cell are different quantities (a weighted ratio beside an
    unweighted one, say). A ``val_batch`` of another kind or jet
```

(The display's code does not change: it reads `order` off the batch and the block sums off the oracle.)

### 8.7 `t3toolbox/optimizers.py`: the translation of the 2026.5.0 call form

`_old_fit`'s docstring, before (`t3toolbox/optimizers.py:202-208`):

```text
    """The oracle and the batch of an old-form fit. Plain kinds: jet shape ``()``; the derivative kinds at order
    ``n``: ``(n,)`` (``(0,)`` at order 0: the old data carry an order axis of length 1), the sample ``(ww, pp)`` the
    lines ``affine_jet(ww, pp)`` (``entries_derivatives``: the apply kind at ``affine_jet(index_to_one_hot(index,
    shape), pp)``), the derivative data and weight through ``prepare_derivative_data`` (the old objective exactly).
    The old weight goes through the old canonicalization (``_canonical_weight``), is broadcast to one value per block
    (probe ``(d,)`` or ``(d, n+1)``, else ``(n+1,)``), and is placed on the data by ``blocks_to_weight``, a weight of
    the type of ``z``. The old data, one dataset for a stacked point, gain size-1 ``C`` axes (shared by the stack)."""
```

After (`:202-204` unchanged; the rest re-filled):

```text
    """The oracle and the batch of an old-form fit. Plain kinds: jet shape ``()``; the derivative kinds at order
    ``n``: ``(n,)`` (``(0,)`` at order 0: the old data carry an order axis of length 1), the sample ``(ww, pp)`` the
    lines ``affine_jet(ww, pp)`` (``entries_derivatives``: the apply kind at ``affine_jet(index_to_one_hot(index,
    shape), pp)``), the derivative data and block weight through ``prepare_probe_derivative_data`` or
    ``prepare_apply_derivative_data`` (the old objective exactly). The old weight goes through the old
    canonicalization (``_canonical_weight``) and is broadcast to one value per block (probe ``(d,)`` or ``(d, n+1)``,
    else ``(n+1,)``): the batch's block weight, chosen for the derivatives of a derivative kind, which the conversion
    multiplies by ``k!``; with no weight a derivative kind's block weight is the ``k!`` table itself (ones in the
    derivatives' coordinates), and a plain kind's is ``None``. An old probe dataset given as one array (the uniform
    layer took one) is first unpacked to its modes. The old data, one dataset for a stacked point, gain size-1 ``C``
    axes (shared by the stack)."""
```

The code (for the build; the note's §2.2 part 4 and plan §4.4's K1 rows):
- a plain kind: `block = None if wm is None else np.ascontiguousarray(np.broadcast_to(wm[:d, 0], (d,)))` and
  `LeastSquaresBatch(kind, (), sample, data, block_weight=block)` (the refusal of a weight for plain apply and
  entries unchanged);
- a derivative kind: `w` as today (`(d, n+1)` or `(n+1,)`, contiguous), then `y, block, _ =
  jets.prepare_probe_derivative_data((n,), data, w)` (probe) or `jets.prepare_apply_derivative_data((n,), data, w)`
  (apply, and entries at the one-hot jet), and `LeastSquaresBatch(base, (n,), jets.affine_jet(main, pp), y,
  block_weight=block)`; with no weight `block` is the `k!` table (D12), so every derivative batch has a block weight;
- for the probe kinds, a `data` that is not a tuple or a list is `ut3_operations.unpack_vectors(data, shape)` first
  (before `_shared_by_the_stack`), since `prepare_probe_derivative_data` takes the ragged form only (decision P4-5);
- no call of `blocks_to_weight` or `prepare_derivative_data` is left in the module (`k1_sites.py`).
Bitwise to today's metric, data and block sums (`k1/part4_check_math.py` 3a to 3f: the translation's own batch today
carries `blocks_to_weight` of exactly this block weight).

`_old_draw`'s docstring, before (`t3toolbox/optimizers.py:243-245`):

```text
    """An old custom draw ``draw(rng) -> (sample_B, data_B)`` as a new one returning a batch: the full per-draw
    conversion (the jets, the data and the weight), with ``minibatch_scale = n / min(batch, n)``, the 2026.5.0
    nominal factor."""
```

After (`:244-245` re-filled):

```text
    """An old custom draw ``draw(rng) -> (sample_B, data_B)`` as a new one returning a batch: the full per-draw
    conversion (the jets, the data and the block weight), with ``minibatch_scale = n / min(batch, n)``, the
    2026.5.0 nominal factor."""
```

The frontend `newton_cg`'s docstring, before (`t3toolbox/optimizers.py:553-555`):

```text
    ``error_table=False`` to print the header lines only (the records are unchanged). Each table is under its own
    batch's weight: give ``val_batch`` a weight of the same form as ``batch``'s, or the training and validation cells
    are different quantities. With a ``regularizer`` attached the objective is shown split as ``obj = misfit + reg``
```

After (`:553` and `:555` unchanged; `:554` rewritten as two full lines, so that `:555` stays and no short line is left
(review r1, finding 5)):

```text
    ``error_table=False`` to print the header lines only (the records are unchanged). Each table is under its own
    batch's weights; the block weight, one number per block, cancels in each ratio, as does a full weight constant
    within a block: give ``val_batch`` a full weight of the form of ``batch``'s, or the training and validation cells
    are different quantities. With a ``regularizer`` attached the objective is shown split as ``obj = misfit + reg``
```

The module docstring's "**The old call form** ``(geometry, kind, sample, data, x0, order=, weight=, ...)``" (`:37`)
and the frontend's `ω` lines (`:551`, `:556`, `:626`) stay (decision P4-6).

### 8.8 `t3toolbox/fitting.py`

#### 8.8.1 The re-exports of the two-weight functions arrive in part 4 (decision P4-1, ruled: accepted)

Part 4 must rewrite the two page doctests that build a weighted batch (§8.9): the batch's field `weight` is gone, and
a page reaches the library through `t3toolbox.fitting` ("a fit needs no import from ``t3toolbox.backend``"). Their new
text needs `prepare_probe_derivative_data`, which the note re-exported in part 5 (D4). **Ruled (the orchestrator):
part 4 adds the six re-exports of D4** (`probe_data_metric`, `apply_data_metric`, `entries_data_metric`,
`derivative_block_weight_to_taylor`, `prepare_probe_derivative_data`, `prepare_apply_derivative_data`: additive, the
names approved, ruling 25) and part 5 only removes the four old ones; the two pages' doctests move from part 5 to part
4 and are written once, in their final form.

#### 8.8.2 The module docstring's list (`:36-39`, `:45-47`) and `__all__`

Before (`t3toolbox/fitting.py:36-39`):

```text
  * derivative data to the library's Taylor coefficients: :py:func:`derivatives_to_taylor`,
    :py:func:`taylor_to_derivatives`, :py:func:`derivative_weight_to_taylor_weight`, and
    :py:func:`prepare_derivative_data`, which does the data, the validation data and the weight in one call
    (:py:mod:`t3toolbox.backend.jets`);
```

After (§5's final text, with the two one-weight functions kept until part 5):

```text
  * derivative data to the library's Taylor coefficients: :py:func:`derivatives_to_taylor`,
    :py:func:`taylor_to_derivatives`, :py:func:`derivative_block_weight_to_taylor`, and
    :py:func:`prepare_probe_derivative_data` / :py:func:`prepare_apply_derivative_data`, which do the data, the
    validation data and the block weight in one call (:py:mod:`t3toolbox.backend.jets`); and, for one weight of the
    type of ``z``, :py:func:`derivative_weight_to_taylor_weight` and :py:func:`prepare_derivative_data`;
```

Before (`t3toolbox/fitting.py:45-47`):

```text
  * the data metric: :py:func:`data_metric`, ``gamma * omega**2 * r`` elementwise, what a transpose is applied to for
    the gradient of a weighted fit (a batch has it as the method ``batch.data_metric(r)``), and
    :py:func:`blocks_to_weight`, which makes its weight (of the type of ``z``) from one value per block;
```

After:

```text
  * the data metric: :py:func:`probe_data_metric`, :py:func:`apply_data_metric`, :py:func:`entries_data_metric`,
    ``gamma * block_weight**2 * full_weight**2 * r``, what a transpose is applied to for the gradient of a weighted
    fit (a batch has the metric of its kind as the method ``batch.data_metric(r)``); and the metric of one weight of
    the type of ``z``, :py:func:`data_metric`, with :py:func:`blocks_to_weight`, which makes that weight from one value
    per block;
```

The import from `jets` (`:79-88`) and `__all__` (`:98-107`) gain the six names in the order of §5's list (each import
line one name, as today; `__all__`'s comment `# derivative data, the data metric and its weight (the backend
functions)` becomes `# derivative data and the data metric (the backend functions)`), the four old names kept.

#### 8.8.3 `prepare_batch`'s O-18 sentence (`:596`, one word)

Before (`t3toolbox/fitting.py:596`):

```text
    (structural, before any work; O-18: the data and the weight of a stacked ``x`` carry its stack ``C``, of size 1
```

After:

```text
    (structural, before any work; O-18: the data and the full weight of a stacked ``x`` carry its stack ``C``, of size 1
```

### 8.9 The pages whose doctests build a weighted batch (moved from part 5: the field `weight` goes in part 4)

`docs/fitting_and_optimization.md`, before (`docs/fitting_and_optimization.md:427-438`):

```text
>>> omega = fitting.blocks_to_weight('probe', (3,), blocks, y3)                 # a weight of the type of z
>>> y, w, _ = fitting.prepare_derivative_data('probe', (3,), y3, omega)
>>> model = fitting.local_model(t3m.MANIFOLD, fitting.LeastSquaresOracle(),
...                             fitting.LeastSquaresBatch('probe', (3,), affine_jet(ww3, pp3), y, weight=w), x)
>>> np.shape(w)                                                                 # (d,) + F + W + (edge,), W and edge 1
(3, 4, 1, 1)
>>> # plain probe: one value per mode, placed the same way:
>>> per_mode = fitting.blocks_to_weight('probe', (), np.array([0.5, 1.0, 2.0]), pdata)
>>> model = fitting.local_model(t3m.MANIFOLD, fitting.LeastSquaresOracle(),
...                             fitting.LeastSquaresBatch('probe', (), ww, pdata, weight=per_mode), x)
>>> print(model.gradient.is_gauged())
True
```

After (`:422-426` above it unchanged):

```text
>>> y, block, _ = fitting.prepare_probe_derivative_data((3,), y3, blocks)      # the Taylor block weight, k! blocks
>>> batch = fitting.LeastSquaresBatch('probe', (3,), affine_jet(ww3, pp3), y, block_weight=block)
>>> model = fitting.local_model(t3m.MANIFOLD, fitting.LeastSquaresOracle(), batch, x)
>>> np.shape(block)                                                             # the block shape (d,) + F
<to be pasted: (3, 4)>
>>> # plain probe: one value per mode, the block weight as it is:
>>> batch = fitting.LeastSquaresBatch('probe', (), ww, pdata, block_weight=np.array([0.5, 1.0, 2.0]))
>>> model = fitting.local_model(t3m.MANIFOLD, fitting.LeastSquaresOracle(), batch, x)
>>> print(model.gradient.is_gauged())
<to be pasted: True>
```

(`y3` is a list of `d` arrays, `derivative_data`'s output: the ragged form `prepare_probe_derivative_data` takes. The
page's narrative around it, `:405-420`, is P19's.)

`docs/numerical_contracts.md`, before (`docs/numerical_contracts.md:93-95`):

```text
>>> taylor_y, taylor_w, _ = fitting.prepare_derivative_data('probe', (1,), y, None)   # Taylor coefficients
>>> oracle = fitting.LeastSquaresOracle()
>>> batch = fitting.LeastSquaresBatch('probe', (1,), fitting.affine_jet(ww, pp), taylor_y, weight=taylor_w)
```

After (the outputs below it, `:103-110`, re-pasted from the run: the numbers are the same, `k1/part4_check_math.py` 3b):

```text
>>> taylor_y, taylor_block, _ = fitting.prepare_probe_derivative_data((1,), y)       # Taylor coefficients
>>> oracle = fitting.LeastSquaresOracle()
>>> batch = fitting.LeastSquaresBatch('probe', (1,), fitting.affine_jet(ww, pp), taylor_y, block_weight=taylor_block)
```

**This page is red on the working tree and was not recorded at part 2** (§8.11 (a), item 6).

### 8.10 The deletions, and every text that names them

A grep of `t3toolbox/`, `tests/`, `docs/` and `examples/` (`.py`, `.md`, `.rst`) for each deleted name, with what
happens to each hit:

| name | library | tests | pages |
|---|---|---|---|
| `pack_data` | `uniform_fitting.py:7`, `:26`, `:61-91`, `:101`, `:120-121` (§8.2) | `test_oracle_data_space.py:37`, `:197`; `backend/test_uniform_fitting.py:339`, `:356`, `:362` (§8.11 (b)) | `docs/naming_conventions.md:220` (prose, P19's: a backticked name, no cross-reference, so Sphinx does not see it) |
| `_pack_data_space` | `ut3_operations.py:211-240`; `uniform_fitting.py:90` | none | none |
| `check_weight` | `jets.py:58`, `:90`, `:223`, `:1252-1257`, `:2249`, `:2385`, `:2410`, `:2455-2535`; `backend/fitting.py:186`, `:203` (§8.1.5, §8.4) | `test_jets.py` (21 lines), `test_dispatch.py:825`, `test_jax_absent.py:182`, `test_data_preparation.py:11`, `:94`, `:106` (§8.11 (b)) | none |
| `_arrays_of`, `_y_times_metric_y`, `_y_metric_y`, `_y_block_metric_y` | `backend/fitting.py:311-407`, `:576`, `:585` | none | none |

### 8.11 What part 4 turns green, the test files it touches, and what the texts commit the build to

#### (a) How each recorded cause of the red turns green

The record: `k1/part2_EXPECTED_RED.txt` (172 nodes: 461 subtests or nodes `[1/2]`, 173 `[3]`, 6 `[4]`, 5 `[C]`) and
`k1/part2_outside_suite.txt`. Part 3 adds none (its targeted run, `k1/part3_targeted_v.log.gz`; its full record is the
reviewer's, being made). Part 4 removes every cause, by the changes below, and **nothing is expected to stay red**.

1. **`[1/2]`, a probe weight of the old placed form (an edge of 1) reaching the engine through the bridge.** The cause
   is the batch's one field and the bridge line `full_weight=batch.weight`. Part 4 gives the batch its two fields and
   the oracle passes `block_weight=batch.block_weight, full_weight=batch.full_weight` (§8.1.9); what each route built
   with `blocks_to_weight` or `prepare_derivative_data` now builds a block weight:
   - **through the harness** (`tests/_fits.py`; the record's route of 100 of the 172 nodes, counted by the route of
     each node's first red subtest: `backend/test_curvature`, `test_optimizers`, `test_uniform_curvature`,
     `test_padded_start`, `test_optimizer_display`, `test_dispatch`): `fit(...,
     block_weight=, full_weight=)` passes the blocks straight in, `derivative_fit(..., block_weight=)` goes through
     `prepare_{probe,apply}_derivative_data`, whose `k!` table (with no weight) or `k! b` is the block weight. The
     calling tests change by the keyword only (`weight=` to `block_weight=`, D5), and their numbers are bitwise
     today's (`k1/part4_check_math.py` 3b, 3c);
   - **through a backend optimizer or local model** (19 nodes: `test_uniform_curvature`, `test_optimizers_frontend`'s
     `TestFrontendExactNewton`): their problems come from the harness (`old_vocabulary`, `derivative_fit`): as above;
   - **through the frontend** (37 nodes): the old call form through the translation (§8.7: `TestTheTranslation`'s
     probe rows, `test_per_mode_weight_recovers`, `test_the_old_plain_probe_weight_of_length_one_broadcasts`,
     `test_jax_absent`'s subprocess, `test_dispatch`'s `use_jit` runs); `_fmodel` and `old_model` through
     `F.old_vocabulary` (the harness); batches built by hand with `blocks_to_weight` or `prepare_derivative_data`
     (`test_fitting.TestResidualWeighting`, `TestPerModeWeightRowCount`, `test_dispatch.test_jit_fitting`,
     `test_jit_uniform_weighted_gn_model`) rewritten with `block_weight=` (audit (c) pairs each);
   - **through the oracle** (12 nodes, among them the `[3]` and `[4]` nodes of items 2 and 3, and
     `test_least_squares_oracle.TestTheMinibatchScale`, `test_oracle_data_space.TestAZeroWeightDeletesASample`): batches
     built by hand, rewritten as above;
   - **at the engine directly** (4 nodes): `test_least_squares_oracle...test_computed_names_is_what_the_engine_runs` mirrors
     the oracle's call (`full_weight=b.weight` today): it passes the batch's two fields as the oracle will; and
     `test_oracle_sweep`'s three nodes, whose sweeps build their fits with `F.old_vocabulary` (the harness) and the old
     call form (the translation): no change in `tests/oracle_sweeps/` (no batch there names a weight, by `ast`).
2. **`[3]`, a `y` with a size-1 `W`, jet or edge axis reaching the engine through the oracle**
   (`test_block_sums.TestAgainstDenseSums::test_engine_and_oracle`'s oracle half, 80 subtests;
   `test_oracle_data_space.TestFResolution`, 88; `TestUnbiasedOverEverySubset`, 5: the 173 of the record). These tests passed a form that is
   refused for good (plan §2.2): their `y` is written out to `z`'s shape but on the stack axes (the engine half of
   `test_engine_and_oracle` does it since part 2, `written_out`), with the same values, so each assertion is kept and
   compared with the same dense sums; and the old size-1 forms are asserted refused once each (a `y` with a `W` of 1,
   with an edge of 1, with a jet axis of 1), at the oracle (by the engine, and by the oracle's own sums for
   `y_block_sumsq` alone, decision P4-3). `test_block_sums.TestSharedData`'s "shared by the samples" case (green so far,
   since `y_block_sumsq` alone never met the engine) becomes the refusal of that `y`, its count kept for a full weight
   with a `W` of 1 (note §6.2).
3. **`[4]`, a full-form weight with a jet axis of 1, built by hand** (`test_engine_and_oracle` 2, `TestFResolution`
   3, `test_block_sums.TestTheScale` 1: the record's 6): a weight per sample constant over the slots: written out on the jet axes as a full weight
   (`np.broadcast_to`, the same values; a reason line each in the weights audit), or, where it is constant off the
   blocks, a block weight.
4. **`[C]`, the consequences** (5): each final assertion reads what its red subtests fill; green with them.
5. **Outside the suite** (`k1/part2_outside_suite.txt`): the four examples are old-form calls, translated (§8.7); the
   page `docs/fitting_and_optimization.md`: `:87`, `:569`, `:672` (and the 30 `NameError`s downstream) are old-form
   calls, translated; `:429` and `:435` are the batches built by hand, rewritten in part 4 (§8.9).
6. **Not in the record, found now: `docs/numerical_contracts.md:98`**, red since part 2 and missed by the record,
   turned green by part 4's rewrite of `:93-95` (§8.9). It is red by cause 1 (the
   `k!` table placed by `prepare_derivative_data`, an edge of 1; checked: `python -m doctest docs/numerical_contracts.md`
   fails at `:98` with the engine's refusal of the full weight `(2, 1, 1)`). Part 2's record missed it because
   **`python -m doctest` stops at the first file that fails** (CPython's `doctest._test`: `if failures: return 1`
   inside the loop over the files): the pages step of `run_gate.sh`, which is CI's command, ran only the pages up to
   `docs/fitting_and_optimization.md` in alphabetical order. Rewritten in part 4 (§8.9). Every page after it in that
   order is unverified since part 2: the build must run each page on its own (a static grep finds no other page
   with a weighted batch or a derivative kind: `glossary.md`, `naming_conventions.md`, `numerical_contracts.md`,
   `release_notes.md`, `sharing.md`, `uniform_*.md`, `weighting.md` and `contributor/*.md` name none in a doctest).
   **Ruled (the orchestrator):** `run_gate.sh` runs each page on its own from now on (on a green tree the old step was
   sound: it passes only if every page ran), and the pages' red record is retaken page by page.
7. **Newly touched by part 4, not red today:** every test that builds a batch with `weight=`, replaces it with
   `dc.replace(batch, weight=...)`, reads `batch.weight`, or calls `check_weight` or `pack_data` (§8.10, (b)). These
   would raise `TypeError` or `AttributeError` with the field gone; part 4 rewrites each, with a reason line where a
   weight becomes `full_weight=`.

Part 4's green run is the first check of part 2's engine on the cases hidden behind a red node (note §2.2): the
harness's and the translation's probe fits, weighted and derivative, run the engine with a block weight for the first
time through a fit.

Risks I see, for the build's run to settle: an old-form or harness call that passes probe derivative data as one
array (the translation unpacks it, P4-5; `tests/_fits.derivative_fit` does not, and would raise naming
`unpack_vectors`); a test that hands the oracle a `y` with a size-1 axis for `y_block_sumsq` alone (refused from part
4 by P4-3; `TestSharedData` is the one I know of).

#### (b) The test files part 4 touches

**The list is a scan's output, not a hand count** (the hand-made lists were found incomplete three times; the
orchestrator's ruling on review r1, finding 3): `k1/part4_sites.py` (standard library, `ast`; the library's code and
its doctests, the tests, the examples, the pages' doctests) finds every `weight=` keyword (a batch constructor,
`replace`, the harness, a test-local helper, any callee), every function or lambda with a parameter `weight`, every
read of `.weight`, every string literal `'weight'` (a field named by a string: `getattr`, a tuple of field names, a
dict key) and every call or definition of `check_weight`, `pack_data`, `_pack_data_space`. Each site is CHANGE, or
KEEP by an explicit table in the script with its reason (the 2026.5.0 vocabulary and old-form optimizer calls, which
keep `weight`; subTest labels; the one-weight functions of `jets` and lambdas over them, deleted in part 5; engine-level
helpers and the dense oracles of one full-form weight; the engine tests' own `Case` fields). On part 3's tree (with
part 4 not built), one line per file holding a site to change (the counts by kind of site; the last column the kept
sites):

| file | to change: `weight=`, `def`, `.weight`, `'weight'`, deleted calls | kept |
|---|---|---|
| `t3toolbox/backend/fitting.py` | W= 4 DEF 4 .w 9 'w' 2 CALL 1 | 0 |
| `t3toolbox/backend/jets.py` | W= 0 DEF 1 .w 0 'w' 0 CALL 7 | 6 |
| `t3toolbox/backend/uniform_fitting.py` | W= 1 DEF 0 .w 3 'w' 0 CALL 7 | 0 |
| `t3toolbox/backend/ut3_operations.py` | W= 0 DEF 0 .w 0 'w' 0 CALL 1 | 0 |
| `t3toolbox/optimizers.py` | W= 2 DEF 0 .w 0 'w' 0 CALL 0 | 7 |
| `tests/_fits.py` | W= 6 DEF 2 .w 2 'w' 0 CALL 0 | 4 |
| `tests/backend/test_curvature.py` | W= 30 DEF 6 .w 4 'w' 0 CALL 0 | 2 |
| `tests/backend/test_optimizer_display.py` | W= 5 DEF 1 .w 0 'w' 0 CALL 0 | 0 |
| `tests/backend/test_optimizers.py` | W= 8 DEF 0 .w 4 'w' 0 CALL 0 | 0 |
| `tests/backend/test_uniform_curvature.py` | W= 4 DEF 5 .w 1 'w' 0 CALL 0 | 0 |
| `tests/backend/test_uniform_fitting.py` | W= 2 DEF 0 .w 0 'w' 0 CALL 2 | 0 |
| `tests/backend/test_zero_reference.py` | W= 1 DEF 0 .w 0 'w' 0 CALL 0 | 0 |
| `tests/test_block_sums.py` | W= 4 DEF 0 .w 0 'w' 1 CALL 0 | 4 |
| `tests/test_data_metric.py` | W= 4 DEF 0 .w 0 'w' 0 CALL 0 | 9 |
| `tests/test_data_preparation.py` | W= 0 DEF 0 .w 0 'w' 0 CALL 1 | 0 |
| `tests/test_dispatch.py` | W= 6 DEF 5 .w 3 'w' 0 CALL 1 | 11 |
| `tests/test_fitting.py` | W= 4 DEF 0 .w 0 'w' 0 CALL 0 | 4 |
| `tests/test_jets.py` | W= 0 DEF 0 .w 0 'w' 0 CALL 7 | 4 |
| `tests/test_least_squares_oracle.py` | W= 4 DEF 2 .w 11 'w' 2 CALL 0 | 0 |
| `tests/test_optimizers_frontend.py` | W= 1 DEF 0 .w 4 'w' 0 CALL 0 | 17 |
| `tests/test_oracle_data_space.py` | W= 24 DEF 0 .w 7 'w' 1 CALL 2 | 1 |
| `tests/test_sampling_typed.py` | W= 1 DEF 0 .w 0 'w' 0 CALL 0 | 2 |
| `tests/test_transposes_typed.py` | W= 1 DEF 0 .w 1 'w' 0 CALL 0 | 0 |
| `tests/test_type_laws.py` | W= 1 DEF 0 .w 0 'w' 0 CALL 0 | 0 |
| `docs/fitting_and_optimization.md` | W= 2 DEF 0 .w 0 'w' 0 CALL 0 | 2 |
| `docs/numerical_contracts.md` | W= 1 DEF 0 .w 0 'w' 0 CALL 0 | 0 |

226 sites to change in 26 files (the library's 5 among them, its doctests included); `docs/contributor/doctest_style.md`
is not scanned (doctest cannot parse it; CI skips it too). **The build's last check: `python3 k1/part4_sites.py`
exits 0 (no site left to change).** Notes on what changes, file by file, where it is more than a keyword (the line
numbers are part 3's tree's):

- `tests/_fits.py`: `fit(geom, kind, sample, y, regularizer=None, block_weight=None, full_weight=None, order=())`
  passes both straight in; `derivative_fit(..., regularizer=None, block_weight=None, shape=None)` through
  `prepare_{probe,apply}_derivative_data`; `shared_over` and `at_element` place and pick `C` on `y` and the full
  weight only (a block weight has no `C`); `uniform` unchanged (`pack_batch(batch, ux.N)`); `old_vocabulary` keeps its
  2026.5.0 `weight` and maps it to the block weight (plain probe `(d,)`, a derivative kind `(n+1,)` broadcast to
  `(d, n+1)` for probe), written apart from the translation. Its module docstring's builders paragraph is rewritten to
  say the harness takes the two weights by name.
- `tests/test_least_squares_oracle.py`: batch constructions (3) and `dc.replace` (1) with the two fields; the engine
  rows' `full_weight=b.weight` (11 reads) become the two fields; `TestTheBatch.test_take` and `test_check` gain the
  two weights (the block weight untouched by `take`; `check`'s refusals of each weight); `TestTheBatchConstructor`'s
  keyword-only test names `block_weight` and `full_weight`; the pytree round trip with both leaves; its own
  one-weight oracles `y_metric_y` and `y_block_metric_y` (`:96-113`) take the two weights (written out by
  `tests/oracle_sweeps/oracle.py`'s two-weight functions, no library code).
- `tests/test_oracle_data_space.py` (rewritten, note §6.2): `TestCheckBatch` (both weights, each refusal);
  `TestTake.test_y_and_the_weight_against_index_loops` (index loops for `y` and the full weight, the block weight passed
  through), `test_a_mode_leading_weight_is_drawn_after_its_mode_axis` (a packed full weight drawn after its mode axis);
  `TestPacking` (`pack_data` goes: `pack_batch` with `pack_vectors` against loops, finite junk in the padding, the three
  refusals; its loop over the fields by name, `:305`, as `test_block_sums`' `with_garbage`); `TestFResolution`,
  `TestUnbiasedOverEverySubset` (cause 2); `TestAZeroWeightDeletesASample`, `TestStackedDataAreSeparateFits` (the two
  fields); new: `y_block_sumsq` and `f_resolution`'s `<y, M y>` with `inf` and `nan` in the padding of a packed `y` and
  full weight, finite and the ragged's (note §6.3); the oracle's own refusal of a `y` with a `W` of 1 for
  `y_block_sumsq` alone (P4-3); and, from the builder's reading: the oracle's refusal of a block weight of another shape
  for `y_block_sumsq` alone (a `(d,)` table at `order = (2,)`, ragged and packed), and of a ragged `y` beside a packed
  sample on a uniform frame whose mode is wider than its `N_i` but within `N` (checked before it is packed).
- `tests/test_block_sums.py`: the oracle half of `test_engine_and_oracle` (cause 2, 3), `TestSharedData`,
  `TestNoWeight` (blocks of ones as `block_weight=`), `TestTheScale` (cause 3); `with_garbage` (`:185`, a field named
  by a string in green nodes) puts its junk in `('sample', 'y', 'full_weight')`, never in the block weight, which has
  no edge (and whose last axis may have the size `N`, so the test of the edge it makes would write junk into a block
  table).
- `tests/test_data_metric.py`: the module docstring's item 5 (`:24`, "``data_metric(r, batch.weight,
  batch.minibatch_scale)``") follows `TestBatchMethod`, which is rewritten: the batch's method is the metric of its kind
  with its two weights and scale (against `two_weight_loop`, for the three kinds); its
  `test_a_batch_with_a_weight_per_block_raises_by_rank` loses its subject (a weight per block is the block weight now)
  and becomes the refusal of a block weight of another shape through the method.
- `tests/test_jets.py`: `check_weight`'s rows (`:517-532`, `:649-666`, `:737-739`, `:769-839`) move to the batch's
  `check` (in `test_oracle_data_space.TestCheckBatch`), re-ruled to the full weight's rule (`W` and `C` of 1 pass; a
  jet, edge or mode axis of 1 refused; modes that disagree refused naming `np.broadcast_to`), and
  `test_check_weight_cannot_see_a_transposed_square_weight` keeps its subject on the batch's `check`;
  `TestCheckers.test_no_backend_module_calls_a_checker`'s expected set (`:870`) becomes `{'check_sample',
  'check_data'}`; `TestFrontendReach` (`:918`) loses `check_weight` from its list and gains the six re-exports of
  §8.8.1 in `from_jets` (its docstring's count, twelve, becomes eighteen).
- `tests/test_data_preparation.py:94-106`: its check that a placed equalizing weight is accepted (`check_weight` of
  `blocks_to_weight`) becomes the batch's `check` with the equalizing weight as the block weight.
- `tests/test_dispatch.py`: the batch construction (1), `dc.replace` (1), `batch.weight` (3, `:2297` among them) with
  the two fields; the jitted checkers' row of `check_weight` (`:825`) becomes the batch's `check` with both weights;
  the hand-built weighted batches (of its 10 lines naming `blocks_to_weight` and 9 naming `prepare_derivative_data`,
  those that build a batch) with `block_weight=`; the harness calls `:1472`, `:1510`, `:1708`, `:1899`
  (`block_weight=`); the jitted checker `check` (`:844`) and its four lambdas become the batch's `check`.
- `tests/test_jax_absent.py:182`: `check_weight` in the subprocess becomes the batch's `check` with both weights.
- `tests/test_fitting.py`: batch constructions (4) and `blocks_to_weight` / `prepare_derivative_data` (5) with
  `block_weight=`.
- `tests/test_optimizers_frontend.py`: `TestTheTranslation.test_each_old_form_is_the_new_form` (`:1508-1545`) and
  `TestReview4aChecks.test_the_old_plain_probe_weight_of_length_one_broadcasts` (`:1258`): `batch.weight ==
  blocks_to_weight(...)` becomes `batch.block_weight == ...` (the old `omega` broadcast, times `k!` for a derivative
  kind) and `batch.full_weight is None`; the hand-built weighted batch (1); `TestTheTranslation`'s 19 pins unchanged.
- `tests/backend/test_optimizers.py`: the three test batch subclasses built with `weight=b.weight` (`:1596-1598`) and
  `problem.batch.weight` (`:876`): the two fields; the harness calls with `weight=` (`:330`, `:356`, `:802`, `:1753`,
  `:1777`) become `block_weight=`.
- `tests/backend/test_curvature.py`, `tests/backend/test_uniform_curvature.py`: `batch.weight` read as "the Taylor
  weight, (d, order+1)" (`test_curvature.py:980`, `:1161`, `:1922`, `:2358`; `test_uniform_curvature.py:1731`) becomes
  `batch.block_weight` (it is the block table now, not its placed form: the expressions that read it lose their
  reshapes); harness keywords.
- `tests/backend/test_optimizer_display.py`: batch constructions (3), `dc.replace` (2), `blocks_to_weight` (5), the
  hand-built probe weight with a jet axis and an edge of 1 (`:439`) as a block or written-out full weight; new: the
  display's own query of `('y_block_sumsq',)` alone (`optimizer_display.py:640`, `:643`, on the batch and on the
  validation batch) refuses a validation batch whose block weight is a per-slot table `(n+1,)` on a probe batch with
  `d = n + 1` (review r1, finding 1: without the oracle's check it is read per mode, silently).
- `tests/backend/test_uniform_fitting.py`: the batch construction (1); the harness call `:209` (`block_weight=`);
  `TestPackSampleAndData` (`:338-365`): `pack_data`'s rows become `pack_batch`'s (the probe `y` and full weight by
  `pack_vectors`; apply's data kept as they are).
- `tests/test_transposes_typed.py:249`, `:262`: the per-entry weight as `full_weight=`; `drawn.weight` becomes
  `drawn.full_weight`.
- `tests/test_type_laws.py:86`: the batch method's law with `block_weight=` the blocks (the law holds for the block
  weight directly: `P*` blocks to `Y`).
- `tests/test_sampling_typed.py:294`: the drawn batch with `full_weight=` (its weight is per entry) or `block_weight=`
  where it is the recipe's equalizing blocks (`:264`), as the test reads.
- `tests/backend/test_zero_reference.py`: its one `derivative_fit(..., weight=)` becomes `block_weight=` (the
  harness's keyword).
- `tests/backend/test_padded_start.py`, `tests/test_sharing.py`, `tests/oracle_sweeps/*`: no construction with a weight
  (by `ast`); they turn green through the harness and the translation, and change only if the run says so.
- **The test-local helpers that take a block table as `weight=`** are renamed `block_weight=` with their call sites
  (D5's reason, ruled): `test_curvature.py`'s `_deriv_fit`, `_deriv_fit_away_from_singular`, `_pd_fit`, `_plain_fit`,
  `_plain_fit_away_from_singular`, `_shared_fit`; `test_uniform_curvature.py`'s `_kind_setup`, `_pd`, `_exact_models`,
  `_shared_exact_models`, `_uniform_shared_problem`; `test_optimizer_display.py`'s `_batch`. The 2026.5.0 helpers
  (`old_vocabulary`, `old_model`, `old_factory`, `test_fitting`'s `_model` and `_pair`, `test_dispatch`'s `_fmodel`)
  and the old-form optimizer calls keep `weight`.

#### (c) What the texts commit the build to (not prose; for the implementer and the reviewer)

- The batch: the fields, their order and the two groups of §8.1.3; `_BATCH_LEAVES` with both weights; the
  constructor's `TypeError` names both; nothing about arrays checked at construction (the static fields only).
- `data_metric` calls the metric of the batch's kind (§8.1.4); `check` calls `check_sample`, `check_data`,
  `_check_of_type_of_z(..., size_one=('W', 'C'))` for a full weight that is not `None`, `_read_block_weight` for a
  block weight that is not `None` with the block shape `(len(shape),) + F` / `F` / `()`; `take` gathers `y` and the full
  weight by `_take_data_space` and passes the block weight through.
- The oracle: the bridge's two comment lines go; the engine gets both fields; the four helpers are deleted and
  `_y_metric_y_terms` is the one helper (§8.1.8), with its check of `y` and the full weight by `jets._check_against_z`
  against shapes read off the frame (`N_i` by `sampling_variables.frame_shape`: on a ragged frame every probe object
  mode by mode against `N_i`, a mode-leading array included, as the engine reads it; on a uniform frame a ragged
  object mode by mode against `N_i`, a packed one whole against `(d,)+F+W+C+(N,)`) and
  of the block weight by `jets._read_block_weight` (`d` the frame's), before any packing or broadcast, the packing of
  a ragged object on a uniform frame, the mask by selection with the zero of the array's dtype on both `y` and the
  full weight, one product and one reduction on the packed array, no loop over the modes on the uniform layer, and
  the reductions in `query` (the `C` group found from the end of each term; the terms computed once when both sums
  are wanted); the dispatch reads both weights. **The order: check, pack, mask, multiply.**
- `uniform_fitting`: `pack_data` and `__all__`'s entry deleted; `pack_batch`'s three refusals before any packing, in
  §8.2.4's order, each a `ValueError` naming the object and the mode, the modes' one naming `np.broadcast_to`;
  `ut3_operations._pack_data_space` deleted.
- `jets`: `check_weight` deleted with `__all__`'s entry and every text of §8.4; `_check_of_type_of_z` with `size_one`,
  the reader of `z`'s shapes off the sample, over the new private rule core `_check_against_z` (§8.4.5), which holds
  the count of a probe object's arrays, the rule and the modes' one pattern; `y`'s messages kept word for word where
  the tests match them.
- The translation: §8.7's three bullets; no `blocks_to_weight` or `prepare_derivative_data` left in
  `t3toolbox/optimizers.py`; `ut3_operations` imported for the unpacking.
- The frontend re-exports of §8.8.1 if ruled so (P4-1); the pages of §8.9 with their outputs pasted; each page run on
  its own in the gate (§8.11 (a) 6).
- The mutations of the note's §6.4 part-4 rows, plus: the oracle's sums without their check of `y` (a `y` with a `W`
  of 1 for `y_block_sumsq` alone then counts once per sample: caught by the refusal test); the full weight not masked
  in the oracle's sums (`inf` in its padding: caught); the block weight dropped from the oracle's call of the engine
  (caught by every weighted fit and by `test_computed_names_is_what_the_engine_runs`); `take` gathering the block
  weight (a `ValueError` or a wrong shape: caught by `take`'s test); the oracle's sums without their check of the
  block weight (a `(d,)` table at `order = (2,)` then applied per mode: caught by its refusal test); the oracle's
  sums packing a ragged `y` before checking it (a mode wider than its `N_i` within `N` then passes: caught).
- The battery's oracle rows and the translated runs in the `new` form, bitwise on the ragged layer; on the uniform
  layer `y_block_sumsq` and `f_resolution` to rounding (one reduction over the padded array, note §3). Its rounding
  tags are fixed first (they never matched its keys), and the handover lists the keys compared bitwise and to
  rounding, by class and count.
- The scan of (b), `k1/part4_sites.py`, exits 0 on the built tree: no site left to change.
- The weights audit (`k1/diff_audit.py --part 4`, audit (c)): every `blocks_to_weight` removed paired with a
  `block_weight=`; every new `full_weight=` with a reason line (apply and entries marked).
- `typ.Any` left in the signatures part 4 touches, each with its reason: the batch's `sample`, `y`, `full_weight`
  (§8.1.3); `data_metric`'s `r` and return (a per-mode object in two forms); `_check_of_type_of_z`'s `sample`, `value`;
  `_check_against_z`'s `value` (a per-mode object in two forms, or one array); `_take_data_space`'s `value`
  (unchanged); `_y_metric_y_terms` has none.
---

## 9. Part 5: the public names, the deletions, the pages (in full)

**Status (2026-12-01, the ninth implementer): in full, for review.** Every text part 5 changes in `t3toolbox/` and
`docs/`, before and after, against the tree of `ff31188e` (part 4 committed); line numbers are that tree's. Each "Before"
is quoted from the file (checked by `scratchpad/implementer9/check9.py`: every Before block occurs verbatim at its
lines; every After line in `t3toolbox/` and `docs/` within 120 columns, but the page's line kept byte for byte). Each
"After" is true of the tree at the end of K1 and of nothing later: the forms are today's (D1), `derivatives_to_taylor`
and its siblings keep `kind` (K6), the engine masks by a product (K5). Unchanged lines stay byte for byte; where a
paragraph is re-filled the section says from which line to which. No text below names a part or a slice. The plan of
the build, its tests and its evidence are `K1_part5_PLAN.md`.

**What part 5 changes, by the scan.** `k1/part5_sites.py` (standard library; `ast`, `tokenize`, `doctest`) finds every
reference to the four one-weight functions (`data_metric`, `blocks_to_weight`, `derivative_weight_to_taylor_weight`,
`prepare_derivative_data`) and to the private helpers only they use (computed: `_check_pair`, `_mode_weights`,
`_taylor_weights`), as a definition, a call, an import, a reference, a string, a cross-reference role or a mention, in
the library and its doctests, the tests, the examples and the pages, and gives each its verdict. On `ff31188e`: 236
233 sites. The library: 39 code sites and 15 in its doctests (all inside the deleted functions but the 4 imports, the
8 `__all__` strings and `_taylor_weight`'s message), and 52 in its prose, 20 of them inside the deleted functions and
32 outside (20 lines of §9.3, the others of a split naming only the batch's method; `jets.py`'s module docstring 7;
`_metric` 1; `t3toolbox/fitting.py`'s list 4, on 2 lines). The tests: 100 code sites and 25 in prose. The examples:
none. The pages' doctests: none. The pages' prose: 2, both in `signature_style.md` (§9.5).
Nothing else in `backend/fitting.py`, `optimizer_display.py`, `backend/optimizers.py` or `t3toolbox/optimizers.py`
names an old function (the translation stopped calling them in part 4), and `uniform_tucker_tensor_train.py`, which
the design note listed among the docstring-only modules, has no such line (its transposes say "no metric" only).

### 9.1 `t3toolbox/backend/jets.py`

#### 9.1.1 The module docstring: the paragraph on `kind` (one name out of a list)

Before (`t3toolbox/backend/jets.py:26-29`):

```text
**``kind`` says which type an object is of**, in every function that takes it; the object itself is never
looked at to decide it. For ``'probe'`` the functions that compute (:py:func:`derivatives_to_taylor`,
:py:func:`taylor_to_derivatives`,
:py:func:`prepare_derivative_data`) go over the modes along the first axis of the object and return a tuple, one
```

After (`:26-27` unchanged; `:28-29` become one line; `:30-36` unchanged):

```text
**``kind`` says which type an object is of**, in every function that takes it; the object itself is never
looked at to decide it. For ``'probe'`` the functions that compute (:py:func:`derivatives_to_taylor`,
:py:func:`taylor_to_derivatives`) go over the modes along the first axis of the object and return a tuple, one
```

`:28` is today's short line, left by the part that renamed the derivative functions so that the lines after it
stayed: with `prepare_derivative_data` gone the two lines join, and the paragraph's other lines stay byte for byte.
What the paragraph says stays true of the two functions it then names (they keep `kind` until K6's split, which is not
named in the text).

#### 9.1.2 The module docstring: the data metric's bullet

Before (`t3toolbox/backend/jets.py:40-42`):

```text
- **The data metric** ``M: Y* -> Y``, ``gamma * block_weight**2 * full_weight**2 * r``: what a transpose is applied
  to for the gradient of a weighted fit. :py:func:`probe_data_metric`, :py:func:`apply_data_metric`,
  :py:func:`entries_data_metric`; :py:func:`data_metric` is the metric of one weight of the type of ``z`` (below).
```

After (`:40-41` unchanged):

```text
- **The data metric** ``M: Y* -> Y``, ``gamma * block_weight**2 * full_weight**2 * r``: what a transpose is applied
  to for the gradient of a weighted fit. :py:func:`probe_data_metric`, :py:func:`apply_data_metric`,
  :py:func:`entries_data_metric`; a batch has the metric of its kind as its method ``data_metric``.
```

The batch's method takes the place of the deleted function in the bullet: it is the call a fit makes, and the one
the six modules of §9.3 name first. (The wording is `t3toolbox/fitting.py`'s, §9.2.)

#### 9.1.3 The module docstring: the paragraph on the functions of one weight, deleted

Before (`t3toolbox/backend/jets.py:85-91`) (the paragraph and the blank line after it):

```text
**The functions of one weight of the type of** ``z`` (each axis 1 or ``z``'s size): :py:func:`data_metric` (its
metric, ``gamma * weight**2 * r`` elementwise, with no ``kind``) and, taking ``kind``, :py:func:`blocks_to_weight`
(such a weight from one value per block), :py:func:`derivative_weight_to_taylor_weight` and
:py:func:`prepare_derivative_data`. A :py:class:`~t3toolbox.backend.fitting.LeastSquaresBatch` takes the two weights
above, a block weight as it is; a weight of this one form is a full weight only where its mode, jet and edge axes are
full (the probe weight of :py:func:`blocks_to_weight`, with an edge of 1, is not).

```

After: nothing. The paragraph "**The data coordinates are Taylor coefficients, everywhere.**" (`:92`) then follows
the paragraph "**The two weights.**" (`:64-83`) after one blank line. No other text of the module docstring names
the four functions (the scan, `k1/part5_sites.py`, finds none left in it).

#### 9.1.4 `__all__`

Before (`t3toolbox/backend/jets.py:195-221`):

```text
__all__ = [
    # The data metric
    'probe_data_metric',
    'apply_data_metric',
    'entries_data_metric',
    'data_metric',
    'blocks_to_weight',
    # The dual jet
    'probe_jet_to_dual_jet',
    'apply_jet_to_dual_jet',
    'probe_dual_jet_to_jet',
    'apply_dual_jet_to_jet',
    # Derivative data
    'derivatives_to_taylor',
    'taylor_to_derivatives',
    'derivative_block_weight_to_taylor',
    'prepare_probe_derivative_data',
    'prepare_apply_derivative_data',
    'derivative_weight_to_taylor_weight',
    'prepare_derivative_data',
    # The input jets
    'affine_jet',
    'index_to_one_hot',
    # The checkers of a sample and its data
    'check_sample',
    'check_data',
]
```

After:

```text
__all__ = [
    # The data metric
    'probe_data_metric',
    'apply_data_metric',
    'entries_data_metric',
    # The dual jet
    'probe_jet_to_dual_jet',
    'apply_jet_to_dual_jet',
    'probe_dual_jet_to_jet',
    'apply_dual_jet_to_jet',
    # Derivative data
    'derivatives_to_taylor',
    'taylor_to_derivatives',
    'derivative_block_weight_to_taylor',
    'prepare_probe_derivative_data',
    'prepare_apply_derivative_data',
    # The input jets
    'affine_jet',
    'index_to_one_hot',
    # The checkers of a sample and its data
    'check_sample',
    'check_data',
]
```

#### 9.1.5 `_taylor_weight` folds into `_taylor_block_weight`, its one caller left (decision P5-2)

Before (`t3toolbox/backend/jets.py:307-338`):

```text
def _taylor_weight(
        weight:  typ.Any,           # one array of a weight of the type of z: jet axes after `lead` axes, each 1 or F's
        order:   typ.Tuple[int, ...],
        lead:    int,               # 1 for a mode-leading probe array, else 0
        xnp,
) -> NDArray:                       # slot k of the jet axes multiplied by k_1! ... k_m!; a size-1 jet axis comes back full
    weight_X = xnp.asarray(weight)
    if not order:
        return weight_X
    m = len(order)
    if weight_X.ndim < lead + m:
        raise ValueError('derivative_weight_to_taylor_weight: a weight of rank %d has no %d jet axes after its %d '
                         'leading axes; it is of the type of z, its jet axes first (after the mode axis of a '
                         'mode-leading probe array)' % (weight_X.ndim, m, lead))
    factors_F = xnp.asarray(_factorials(order), dtype=_lowest_precision_dtype(xnp, weight_X))
    return weight_X * factors_F.reshape((1,) * lead + factors_F.shape + (1,) * (weight_X.ndim - lead - m))


def _taylor_block_weight(
        block_weight:  typ.Any,             # a block table: (d,)+F or F, checked by the caller
        order:         typ.Tuple[int, ...],
        lead:          int,                 # 1 for a probe table (its mode axis first), else 0
        xnp,
) -> NDArray:                               # a new array: slot k times k_1! ... k_m!; with no jets a copy
    '''The Taylor block weight of a block table chosen for derivative residuals: a new array in the table's floating
    precision (the default float for an integer table), also with no jets, so that a caller who writes into it (a
    zero on a block) never writes into its own table. With jets, :py:func:`_taylor_weight` on that copy.'''
    dtype = _lowest_precision_dtype(xnp, block_weight)
    if dtype is None:
        dtype = np.dtype(xnp.result_type(float))
    table = xnp.array(block_weight, dtype=dtype)            # a copy, on numpy and on jax
    return _taylor_weight(table, order, lead, xnp) if order else table
```

After:

```text
def _taylor_block_weight(
        block_weight:  typ.Union[NDArray, float],   # a block table: (d,)+F or F, checked by the caller
        order:         typ.Tuple[int, ...],
        lead:          int,                         # 1 for a probe table (its mode axis first), else 0
        xnp,
) -> NDArray:                                       # a new array: slot k times k_1! ... k_m!; with no jets a copy
    '''The Taylor block weight of a block table chosen for derivative residuals: slot ``k`` of its jet axes (after
    ``lead`` mode axes) multiplied by ``k_1! ... k_m!``. A new array in the table's floating precision (the default
    float for an integer table), also with no jets, so that a caller who writes into it (a zero on a block) never
    writes into its own table.'''
    dtype = _lowest_precision_dtype(xnp, block_weight)
    if dtype is None:
        dtype = np.dtype(xnp.result_type(float))
    table = xnp.array(block_weight, dtype=dtype)            # a copy, on numpy and on jax
    if not order:
        return table
    factors_F = xnp.asarray(_factorials(order), dtype=dtype)
    return table * factors_F.reshape((1,) * lead + factors_F.shape)
```

Why (P5-2): with `derivative_weight_to_taylor_weight` and `_taylor_weights` gone, `_taylor_weight`'s one caller is
`_taylor_block_weight`, and every line of it that differs from a table's multiplication is about the deleted weight: its
parameter comment ("one array of a weight of the type of z: jet axes after `lead` axes, each 1 or F's"), its return
comment ("a size-1 jet axis comes back full") and its `ValueError`, whose message names
`derivative_weight_to_taylor_weight` and which cannot be reached from `_taylor_block_weight` (both of its callers check
the table's shape first, `_read_block_weight` and `derivative_block_weight_to_taylor`'s own check). Kept, it would be a
dead branch with a false text; folded, the arithmetic is the same: the same dtype (`_lowest_precision_dtype` of the
copy is the copy's dtype), the same factor array, the same reshape (the table's rank is `lead + m`, so the trailing
`(1,) * (ndim - lead - m)` is empty) and the same one multiply, so the Taylor block weight is bitwise the same (the
battery's derivative rows and `TestTheDerivativeBlockWeight`'s factorials written out pin it). The parameter's type
becomes precise (`typ.Union[NDArray, float]`: the apply kind's table at `order = ()` is a number; `_read_block_weight`
refuses a tuple or a list before it gets here), which moves the comment column; the three comments are today's.

#### 9.1.6 `_metric`: its callers' sentence

Before (`t3toolbox/backend/jets.py:961-964`):

```text
    for either weight and 1 for ``gamma``. It checks nothing: its callers check (the engine on entry; the metrics,
    the dual-jet converters, whose divisor is ``_metric`` of ones, the diagonal of ``M``, and :py:func:`data_metric`
    of this module; the oracle's two sums of the data). Values in a packed ``r_X``'s padding come back multiplied by
    the weights; masking them is the caller's (the engine's, by a product; the oracle's, by selection).'''
```

After (`:961` to the end of the docstring re-filled: the deleted name shortens `:962`):

```text
    for either weight and 1 for ``gamma``. It checks nothing: its callers check (the engine on entry; the metrics
    and the dual-jet converters of this module, whose divisor is ``_metric`` of ones, the diagonal of ``M``; the
    oracle's two sums of the data). Values in a packed ``r_X``'s padding come back multiplied by the weights;
    masking them is the caller's (the engine's, by a product; the oracle's, by selection).'''
```

`_metric`'s first sentence keeps its final form, written by part 3 ("the data metric's one formula, the only place in
the library where the weights are squared and multiplied (the dense reference, which must share no code with what it
checks, reads them by its own)"), which is exactly true once `data_metric` (which read its one weight as a full
weight through `_metric`) is gone; nothing of the first sentence changes. (The engine "on entry": the engine's steps
call `_metric`, and the engine checks on entry; the phrase is part 3's and stays.)

#### 9.1.7 Deleted whole: the four functions and the private helpers only they use

Each span is the definition, its docstring with its doctests, its body and the two blank lines after it; the span
before and after it stays byte for byte. The spans are at `ff31188e`; the scan (`k1/part5_sites.py`) computes the
private helpers by a fixpoint over `jets.py`'s own call graph (a helper is deleted when every caller is deleted):

| span | what | first line | its last caller in the library |
|---|---|---|---|
| `:348-374` | `_mode_weights` | `def _mode_weights(` | `prepare_derivative_data` |
| `:923-942` | `_check_pair` | `def _check_pair(` | `data_metric`, `prepare_derivative_data` |
| `:1162-1343` | `data_metric` | `def data_metric(` | the re-export in `t3toolbox/fitting.py` (none in code) |
| `:1344-1424` | `blocks_to_weight` | `def blocks_to_weight(` | `prepare_derivative_data`; the re-export |
| `:1576-1647` | `derivative_weight_to_taylor_weight` | `def derivative_weight_to_taylor_weight(` | the re-export |
| `:1648-1658` | `_taylor_weights` | `def _taylor_weights(` | the two functions around it |
| `:1659-1767` | `prepare_derivative_data` | `def prepare_derivative_data(` | the re-export |

The section comments (`######## The data metric ####`, `:919-921`; `######## Derivative data ####`, `:1425-1427`) stay:
each still heads functions (`_metric` and the three metrics; `derivatives_to_taylor` and the rest). No import of
`jets.py` becomes unused (`itertools`, `math`, `contractions` keep their users: checked by a script on the tree with the
spans cut), and no kept private helper loses its last caller but `_taylor_weight` (§9.1.5): `_arrays` (`_scale_slots`,
`_prepare_derivative_data`), `_of_type_of_z`, `_kind_and_order`, `_require_kind` (also `data_preparation`),
`_factorials`, `_BLOCKS` (`_read_block_weight`) keep theirs.

`data_metric`'s docstring holds the one example of the limit of a kind-free metric (a packed weight with a mode axis of
1, broadcast over the modes) and, since part 4, its refusal by `probe_data_metric`. Both go with it: the limit has no
function left to show it on, and the refusal is shown by `probe_data_metric`'s own docstring (`:1056-1067`, the packed
full weight with a mode axis of 1) and pinned by `test_data_metric.TestTheThreeMetrics.test_the_refusals` ("a packed
full weight with a mode axis of 1").

### 9.2 `t3toolbox/fitting.py`: the re-exports go (D4)

#### 9.2.1 The module docstring's list

Before (`t3toolbox/fitting.py:36-40`):

```text
  * derivative data to the library's Taylor coefficients: :py:func:`derivatives_to_taylor`,
    :py:func:`taylor_to_derivatives`, :py:func:`derivative_block_weight_to_taylor`, and
    :py:func:`prepare_probe_derivative_data` / :py:func:`prepare_apply_derivative_data`, which do the data, the
    validation data and the block weight in one call (:py:mod:`t3toolbox.backend.jets`); and, for one weight of the
    type of ``z``, :py:func:`derivative_weight_to_taylor_weight` and :py:func:`prepare_derivative_data`;
```

After (`:36-38` unchanged; `:39` ends at the semicolon; `:40` deleted):

```text
  * derivative data to the library's Taylor coefficients: :py:func:`derivatives_to_taylor`,
    :py:func:`taylor_to_derivatives`, :py:func:`derivative_block_weight_to_taylor`, and
    :py:func:`prepare_probe_derivative_data` / :py:func:`prepare_apply_derivative_data`, which do the data, the
    validation data and the block weight in one call (:py:mod:`t3toolbox.backend.jets`);
```

Before (`t3toolbox/fitting.py:46-50`):

```text
  * the data metric: :py:func:`probe_data_metric`, :py:func:`apply_data_metric`, :py:func:`entries_data_metric`,
    ``gamma * block_weight**2 * full_weight**2 * r``, what a transpose is applied to for the gradient of a weighted
    fit (a batch has the metric of its kind as the method ``batch.data_metric(r)``); and the metric of one weight of
    the type of ``z``, :py:func:`data_metric`, with :py:func:`blocks_to_weight`, which makes that weight from one value
    per block;
```

After (`:46-47` unchanged; `:48` ends at the semicolon; `:49-50` deleted):

```text
  * the data metric: :py:func:`probe_data_metric`, :py:func:`apply_data_metric`, :py:func:`entries_data_metric`,
    ``gamma * block_weight**2 * full_weight**2 * r``, what a transpose is applied to for the gradient of a weighted
    fit (a batch has the metric of its kind as the method ``batch.data_metric(r)``);
```

These are the texts `prose_edits.md` §5 listed for part 5 (its first paragraph after the substitution); part 4 wrote
everything else of the list in its final form (§8.8.2), so part 5 only cuts.

#### 9.2.2 The import and `__all__`

Before (`t3toolbox/fitting.py:82-97`):

```text
from t3toolbox.backend.jets import (                # reachable here under their backend names
    derivatives_to_taylor,
    taylor_to_derivatives,
    derivative_block_weight_to_taylor,
    prepare_probe_derivative_data,
    prepare_apply_derivative_data,
    derivative_weight_to_taylor_weight,
    prepare_derivative_data,
    probe_data_metric,
    apply_data_metric,
    entries_data_metric,
    data_metric,
    blocks_to_weight,
    affine_jet,
    index_to_one_hot,
)
```

After:

```text
from t3toolbox.backend.jets import (                # reachable here under their backend names
    derivatives_to_taylor,
    taylor_to_derivatives,
    derivative_block_weight_to_taylor,
    prepare_probe_derivative_data,
    prepare_apply_derivative_data,
    probe_data_metric,
    apply_data_metric,
    entries_data_metric,
    affine_jet,
    index_to_one_hot,
)
```

Before (`t3toolbox/fitting.py:107-118`):

```text
__all__ = ['LocalModel', 'local_model',
           'LeastSquaresOracle', 'LeastSquaresBatch',
           # derivative data and the data metric (the backend functions)
           'derivatives_to_taylor', 'taylor_to_derivatives', 'derivative_block_weight_to_taylor',
           'prepare_probe_derivative_data', 'prepare_apply_derivative_data',
           'derivative_weight_to_taylor_weight', 'prepare_derivative_data',
           'probe_data_metric', 'apply_data_metric', 'entries_data_metric', 'data_metric', 'blocks_to_weight',
           # the input jets (the backend functions)
           'affine_jet', 'index_to_one_hot',
           # preparing the data of a fit (the backend functions, and this module's own rescale_coordinates)
           'data_block_norms', 'equalizing_weight', 'rescale_direction', 'rescale_coordinates',
           't3_unscale_coordinates']
```

After:

```text
__all__ = ['LocalModel', 'local_model',
           'LeastSquaresOracle', 'LeastSquaresBatch',
           # derivative data and the data metric (the backend functions)
           'derivatives_to_taylor', 'taylor_to_derivatives', 'derivative_block_weight_to_taylor',
           'prepare_probe_derivative_data', 'prepare_apply_derivative_data',
           'probe_data_metric', 'apply_data_metric', 'entries_data_metric',
           # the input jets (the backend functions)
           'affine_jet', 'index_to_one_hot',
           # preparing the data of a fit (the backend functions, and this module's own rescale_coordinates)
           'data_block_norms', 'equalizing_weight', 'rescale_direction', 'rescale_coordinates',
           't3_unscale_coordinates']
```

`t3toolbox.fitting` then re-exports fourteen names of the backend (ten of `jets`, four of `data_preparation`) and
has one function of its own of a backend name (`rescale_coordinates`); `tests/test_jets.py`'s `TestFrontendReach`
says "Fourteen" where it says "Eighteen" today, and lists the four old names among those `t3toolbox.fitting` does
not have (§9.6).

### 9.3 The one-line references in the docstring-only modules: fixed substitutions

The transposes' docstrings tell a user what to pass for the gradient of a weighted fit. Each line is changed by one of
four fixed substitutions, `KIND` the kind of the docstring's function (read off its name):

- **S1** `` ``data_metric(r, weight, minibatch_scale)`` (or ``batch.data_metric(r)``) `` becomes
  `` ``batch.data_metric(r)`` (or ``KIND_data_metric``) ``;
- **S1, split**: the same over two lines, the first ending with `(or` and the second starting with
  `` ``batch.data_metric(r)``) ``: the first line's call becomes `` ``batch.data_metric(r)`` ``, the second line's
  becomes `` ``KIND_data_metric`` ``;
- **S1'** (no "or"): `` ``data_metric(r, weight, minibatch_scale)``) `` becomes
  `` ``batch.data_metric(r)`` or ``KIND_data_metric``) ``;
- **S2** `` ``c = data_metric(r, weight, minibatch_scale)`` `` becomes `` ``c = batch.data_metric(r)`` ``.

Why this form (decision P5-1): the batch's method is the call a fit makes and cannot forget a drawn batch's scale (the
plan, §2.3), so it comes first; the kind's function is named after it, without its arguments, for a user with no batch
(its five arguments would not fit the line, and a reader follows the name to its signature). Every changed line is
shorter than today's, so no line moves and nothing is re-filled; the rest of each sentence ("which is ``r`` itself with
no weight and no scale") stays true of both calls. The lines, generated and checked by
`scratchpad/implementer9/subs.py` (which also applies them in the build):


`t3toolbox/backend/apply.py:76` (`t3_apply_ambient_transpose`, S1'):

```text
    ``data_metric(r, weight, minibatch_scale)``).
    ``batch.data_metric(r)`` or ``apply_data_metric``).
```

`t3toolbox/backend/apply.py:165` (`tv_apply_transpose`, S1):

```text
    ``data_metric(r, weight, minibatch_scale)`` (or ``batch.data_metric(r)``), which is ``r`` itself with no weight and
    ``batch.data_metric(r)`` (or ``apply_data_metric``), which is ``r`` itself with no weight and
```

`t3toolbox/backend/apply.py:250` (`t3_apply_corewise_transpose`, S1):

```text
    ``data_metric(r, weight, minibatch_scale)`` (or ``batch.data_metric(r)``), which is ``r`` itself with no weight and
    ``batch.data_metric(r)`` (or ``apply_data_metric``), which is ``r`` itself with no weight and
```

`t3toolbox/backend/apply.py:293` (`t3_apply_corewise_hessian`, S1):

```text
    ``data_metric(r, weight, minibatch_scale)`` (or ``batch.data_metric(r)``), which is ``r`` itself with no weight and
    ``batch.data_metric(r)`` (or ``apply_data_metric``), which is ``r`` itself with no weight and
```

`t3toolbox/backend/entries.py:128` (`tv_entries_transpose`, S1):

```text
    ``data_metric(r, weight, minibatch_scale)`` (or ``batch.data_metric(r)``), which is ``r`` itself with no weight and
    ``batch.data_metric(r)`` (or ``entries_data_metric``), which is ``r`` itself with no weight and
```

`t3toolbox/backend/entries.py:211` (`t3_entries_corewise_transpose`, S1):

```text
    ``data_metric(r, weight, minibatch_scale)`` (or ``batch.data_metric(r)``), which is ``r`` itself with no weight and
    ``batch.data_metric(r)`` (or ``entries_data_metric``), which is ``r`` itself with no weight and
```

`t3toolbox/backend/entries.py:253` (`t3_entries_corewise_hessian`, S1):

```text
    ``data_metric(r, weight, minibatch_scale)`` (or ``batch.data_metric(r)``), which is ``r`` itself with no weight and
    ``batch.data_metric(r)`` (or ``entries_data_metric``), which is ``r`` itself with no weight and
```

`t3toolbox/backend/probing.py:125` (`tv_probe_transpose`, S1):

```text
    ``data_metric(r, weight, minibatch_scale)`` (or ``batch.data_metric(r)``), which is ``r`` itself with no weight and
    ``batch.data_metric(r)`` (or ``probe_data_metric``), which is ``r`` itself with no weight and
```

`t3toolbox/backend/probing.py:276` (`t3_probe_corewise_transpose`, S1):

```text
    ``data_metric(r, weight, minibatch_scale)`` (or ``batch.data_metric(r)``), which is ``r`` itself with no weight and
    ``batch.data_metric(r)`` (or ``probe_data_metric``), which is ``r`` itself with no weight and
```

`t3toolbox/backend/probing.py:336` (`t3_probe_corewise_hessian`, S1):

```text
    ``data_metric(r, weight, minibatch_scale)`` (or ``batch.data_metric(r)``), which is ``r`` itself with no weight and
    ``batch.data_metric(r)`` (or ``probe_data_metric``), which is ``r`` itself with no weight and
```

`t3toolbox/manifold.py:766` (`probe_transpose`, S1):

```text
        least-squares fit pass ``data_metric(r, weight, minibatch_scale)`` (or ``batch.data_metric(r)``), which is ``r``
        least-squares fit pass ``batch.data_metric(r)`` (or ``probe_data_metric``), which is ``r``
```

`t3toolbox/manifold.py:772` (`probe_transpose`, S2):

```text
          ``J^T(M r)`` when ``c = data_metric(r, weight, minibatch_scale)``.
          ``J^T(M r)`` when ``c = batch.data_metric(r)``.
```

`t3toolbox/manifold.py:923` (`apply_transpose`, S1, split (first line)):

```text
        the gradient of a weighted least-squares fit pass ``data_metric(r, weight, minibatch_scale)`` (or
        the gradient of a weighted least-squares fit pass ``batch.data_metric(r)`` (or
```

`t3toolbox/manifold.py:924` (`apply_transpose`, S1, split (second line)):

```text
        ``batch.data_metric(r)``), which is ``r`` itself with no weight and no scale. With ``sum_over_samples=True``
        ``apply_data_metric``), which is ``r`` itself with no weight and no scale. With ``sum_over_samples=True``
```

`t3toolbox/manifold.py:926` (`apply_transpose`, S2):

```text
        ``c = data_metric(r, weight, minibatch_scale)``; with ``sum_over_samples=False`` it becomes the result's tangent
        ``c = batch.data_metric(r)``; with ``sum_over_samples=False`` it becomes the result's tangent
```

`t3toolbox/tucker_tensor_train.py:3837` (`probe_corewise_transpose`, S1):

```text
        least-squares fit pass ``data_metric(r, weight, minibatch_scale)`` (or ``batch.data_metric(r)``), which is ``r``
        least-squares fit pass ``batch.data_metric(r)`` (or ``probe_data_metric``), which is ``r``
```

`t3toolbox/tucker_tensor_train.py:3839` (`probe_corewise_transpose`, S2):

```text
        Gauss-Newton gradient ``J^T(M r)`` when ``c = data_metric(r, weight, minibatch_scale)``); ``False`` keeps the
        Gauss-Newton gradient ``J^T(M r)`` when ``c = batch.data_metric(r)``); ``False`` keeps the
```

`t3toolbox/tucker_tensor_train.py:3904` (`apply_ambient_transpose`, S1'):

```text
        fit's, pass ``data_metric(r, weight, minibatch_scale)``). See *Batching & stacking* §11
        fit's, pass ``batch.data_metric(r)`` or ``apply_data_metric``). See *Batching & stacking* §11
```

`t3toolbox/tucker_tensor_train.py:4007` (`apply_corewise_transpose`, S1, split (first line)):

```text
        gradient of a weighted least-squares fit pass ``data_metric(r, weight, minibatch_scale)`` (or
        gradient of a weighted least-squares fit pass ``batch.data_metric(r)`` (or
```

`t3toolbox/tucker_tensor_train.py:4008` (`apply_corewise_transpose`, S1, split (second line)):

```text
        ``batch.data_metric(r)``), which is ``r`` itself with no weight and no scale. ``sum_over_samples=True`` (the
        ``apply_data_metric``), which is ``r`` itself with no weight and no scale. ``sum_over_samples=True`` (the
```

`t3toolbox/tucker_tensor_train.py:4010` (`apply_corewise_transpose`, S2):

```text
        ``c = data_metric(r, weight, minibatch_scale)``); ``False`` keeps the probe stack ``W`` (one gradient set per
        ``c = batch.data_metric(r)``); ``False`` keeps the probe stack ``W`` (one gradient set per
```

`t3toolbox/tucker_tensor_train.py:4148` (`probe_corewise_hessian`, S1'):

```text
        ``data_metric(r, weight, minibatch_scale)``). ``core_directions`` as in :py:meth:`probe_corewise_tangent`.
        ``batch.data_metric(r)`` or ``probe_data_metric``). ``core_directions`` as in :py:meth:`probe_corewise_tangent`.
```


### 9.4 The fitting layer, the optimizers, the display: nothing names an old function

`backend/fitting.py`, `backend/uniform_fitting.py`, `backend/optimizers.py`, `backend/optimizer_display.py` and
`t3toolbox/optimizers.py` have no reference to the four functions or their helpers, in code or in prose (the scan;
`backend/fitting.py`'s two hits are the batch's own method `data_metric` and its `:py:meth:` role, which the scan reads
as the method). The translation of the 2026.5.0 call form builds its batch with the block weight and
`prepare_{probe,apply}_derivative_data` since part 4. Part 5 changes nothing in these modules.

**Read for the one weight, as a first reader (not names; for the orchestrator, point 1 of the plan's §6):** the frontend
module `t3toolbox/fitting.py` still writes the objective with an undefined `ω`, `½‖ω⊙(S(X) − y)‖²` (`:7`), and its
`LocalModel.gradient` comment `M = gamma * omega**2` (`:466`); `backend/optimizers.py` defines `ω` once as the product
of the batch's two weights (`:307-308`, part 4), and `backend/geometry.py` writes `omega^2` in four comments and
docstrings (`:492`, `:497`, `:641`, `:1058`) without a definition. Read with `ω = block_weight * full_weight` each is
true; none says the one weight. I propose no change in K1 (P5-6): the backend's definition is the one place, and the
frontend's two lines are the narrative's (P19 rewrites `fitting_and_optimization.md` §4.6 with the two weights).


### 9.5 `docs/contributor/signature_style.md`: the exemplar of the sampling signatures

Before (`docs/contributor/signature_style.md:99-114`):

```text
  **role name**, where the comment gives one (a return, mostly), comes first, with a colon:
  `# M r: Y, gamma * omega**2 * r elementwise`; `# z: P⊗V_i*, len=d, elm_shape=F+W+C+(Ni,)`. A placement or dtype
  **tag** comes after the shape: `# len=d+1, elm_shape=C+(r,), HOST bool, static`. A signature whose arguments are
  not data- or parameter-space objects keeps `len` first, with no type. The point of a corewise call is
  `X` (`# the point: X, (B, G), ...`); a manifold frame, its centers `Vc` and the weight `omega` take a role
  and no type (the frame is not in its own `X`; `omega**2` is the diagonal of `M`). A transpose at a frame
  returns `X*` in a tangent's container, before the projection. The exemplar is
  `backend/jets.py`'s `data_metric`:

  ```python
  def data_metric(
          r:                typ.Any,                  # Y*, of the type of z, no K: probe len=d (or packed (d,)+...), elm_shape=F+W+C+(Ni,); apply F+W+C; entries W+C
          weight:           typ.Optional[typ.Any],    # omega, of the type of z: each axis 1 or r's size; None = ones
          minibatch_scale:  typ.Optional[typ.Any],    # gamma: a number or a 0-d array (traced under jit); None = 1
  ) -> typ.Any:                                       # M r: Y, gamma * omega**2 * r elementwise, r's structure (a tuple for a tuple or a list)
  ```
```

After (`:99` unchanged; `:100` one example replaced; `:103` to `:106` re-filled; the block replaced):

```text
  **role name**, where the comment gives one (a return, mostly), comes first, with a colon:
  `# M r: Y, in r's form`; `# z: P⊗V_i*, len=d, elm_shape=F+W+C+(Ni,)`. A placement or dtype
  **tag** comes after the shape: `# len=d+1, elm_shape=C+(r,), HOST bool, static`. A signature whose arguments are
  not data- or parameter-space objects keeps `len` first, with no type. The point of a corewise call is
  `X` (`# the point: X, (B, G), ...`); a manifold frame and its centers `Vc` take a role and no type (the frame is
  not in its own `X`), and the two weights take no type (a weight is not an element of `Y` or `Y*`:
  `gamma * block_weight**2 * full_weight**2` is the diagonal of `M`). A transpose at a frame returns `X*` in a
  tangent's container, before the projection. The exemplar is `backend/probing.py`'s `t3_probe_corewise_transpose`:

  ```python
  def t3_probe_corewise_transpose(
          x:                 typ.Tuple,                    # the point: X, (tucker_cores, tt_cores)
          ww:                typ.Sequence[NDArray],        # input jets: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,)
          c:                 typ.Sequence[NDArray],        # P*⊗V_i, len=d, elm_shape=F+W+[K]+C+(Ni,)
          order:             typ.Tuple[int, ...] = (),     # the jet shape; F=tuple(n+1 for n in order)
          sum_over_samples:  bool = True,                  # False: W joins the stack, W+K+C
  ) -> typ.Tuple[
          typ.Tuple[NDArray, ...],                         # Tucker-core blocks: X*, len=d, elm_shape=[W]+[K]+C+(nDi,Ni)
          typ.Tuple[NDArray, ...],                         # TT-core blocks:     X*, len=d,
                                                           #   elm_shape=[W]+[K]+C+(ri,nDi,r(i+1))
  ]:
  ```
```

### 9.6 The tests' texts (reviewed with the build, `K1_DESIGN_NOTE.md` §10)

Which tests go, which are re-based and on what, is the plan's §2. The texts that change with them:

- **`tests/test_data_metric.py`, the module docstring** (`:5-27`): its subject becomes the three metrics and the batch's
  method. Item 1 (`TestValues`) is re-based: the full weights the rule allows (per entry; per sample, `W` full and the
  structural axes exact; a `C` of 1; every stack axis 1), against `metric_loop`; item 2 (`TestStructure`) goes; item 3
  (`TestPrecision`) on `apply_data_metric` with a full weight; item 4 becomes "the block weight is the old block
  weighting, bitwise" (the one test of `TestBlocksToWeight` kept, renamed); item 5 unchanged; an item for
  `TestTheThreeMetrics` (it has none today). Written in full with the build.
- **`tests/test_jets.py`**: the module docstring's items 2 ("The data metric and its weight are tested in
  ``test_data_metric.py``" becomes "The data metrics are tested in ``test_data_metric.py``") and 4 (the weight
  conversion and ``prepare_derivative_data`` go from the list; "the weight ``k_1! ... k_m!`` when none is given"
  becomes "the block weight ``k_1! ... k_m!`` when none is given, for apply ``F`` and for probe ``(d,) + F``");
  `TestFrontendReach.test_the_names_of_t3toolbox_fitting`'s docstring "Eighteen" becomes "Fourteen";
  `TestCheckers.test_the_batch_check_passes_each_good_weight_and_none`'s docstring "the blocks placed by
  ``blocks_to_weight``" becomes "the blocks placed with size 1 off ``F`` (by the test)"; `TestDerivativeData`'s
  `test_no_weight_returns_the_factorials` docstring loses "in the form of ``blocks_to_weight`` (size 1 off the jet
  axes)" and says the table (`F`, `(d,) + F`). `TestTheDerivativeBlockWeight`'s P3-5 docstring keeps its history
  ("``prepare_derivative_data`` read mode 0's alone"): a KEEP of the scan.
- **`tests/test_type_laws.py`, the module docstring** item 1: "``blocks_to_weight`` maps ``P*`` blocks to a ``P*``
  weight; the batch's method follows the law with its weight" becomes "the batch's method follows the law with its block
  weight", and the metric's laws are said of ``probe_data_metric`` and ``apply_data_metric`` with a full weight.
- **`tests/test_dispatch.py`**: `_data_metric_cases`' docstring (the three metrics, both weights, the scale traced);
  `test_jit_data_metric_and_blocks_to_weight` renamed `test_jit_the_three_data_metrics`, its docstring "The same for
  the three data metrics, the scale traced where it is an argument"; the line `:694` loses its one-weight comment
  (`blocks` is drawn directly, `(d,) + F`).
- **The substitution PREP** (five docstrings that say a fit's derivative data go "through ``prepare_derivative_data``",
  false since part 4): `` ``prepare_derivative_data`` `` becomes `` ``prepare_probe_derivative_data`` /
  ``prepare_apply_derivative_data`` `` (or the one of the kind where the text has one kind) in `tests/_fits.py:189`,
  `tests/test_dispatch.py:56`, `tests/test_fitting.py:380` and `:418`, `tests/backend/test_curvature.py:953` (probe),
  `tests/backend/test_optimizers.py:315`; each paragraph re-filled from the changed line to its end where the line
  grows past 120.
- **Kept on purpose** (the scan's KEEP): `tests/test_oracle_data_space.py:298` (a docstring's history: what the test
  drew before), `tests/test_sampling_definitions.py:731` (a subTest label naming the old full form, which the test
  refuses as a block weight), `tests/test_jets.py:358` (history, above).

### 9.7 `tests/oracle_sweeps/oracle.py`: nothing goes

The design note's part 5 deletes "`tests/oracle_sweeps/oracle.py`'s old full-form functions if no caller is left".
Every one has callers, and none calls the library: `weighted_residual` and `misfit` (the archived sweeps,
`sweep_models.py`, `sweep_exact.py`, `sweep_optimizers.py`, and the tests that compute a dense objective through `misfit`), `weighted_residual_full`
and `weighted_full` (`tests/test_block_sums.py`'s dense sums), `misfit_full` (`test_transposes_typed`,
`test_dense_oracle`, `test_oracle_data_space`), `expand`, `S_taylor`, `sumsq`, and the two-weight `weighted_residual_two`,
`weighted_two`, `block_sumsq_full`. They are dense oracles of a weight of the old full form (each axis 1 or the data's
size), written out by `np.repeat`, which is still a legal description of a full weight (whose structural axes are
then full) and of the old vocabulary the sweeps keep. The README's policy (byte-close to the archived originals) is
kept: no line of `oracle.py` or of the README changes.

### 9.8 The pages

**Doctests:** none calls an old function (the scan; part 4 rewrote the two pages whose doctests built a weighted
batch). **Prose that K1 makes false, for P19** (narrative pages; none is changed in K1):

| page | lines | what is false after K1 |
|---|---|---|
| `docs/fitting_and_optimization.md` | `:381-415` (§4.6, its heading and prose) | one `ω` "owned by the kind", "a matrix over two axes" applied with right-aligned broadcasting; "more rows than modes are ignored"; a 2-D `(d, 1)` rejected: the two weights, the exact block shape, no broadcasting of a block weight |
| `docs/fitting_and_optimization.md` | `:128` | "`weight` is an `ω[mode, order]` matrix with broadcasting" (the old call form; P17 deletes the form) |
| `docs/glossary.md` | `:456-458` | "residual weight (`weight=`, `ω`; per-order, per-mode)": the two weights, `block_weight` and `full_weight` |
| `docs/glossary.md` | `:41` | "Unrelated to the residual weight `weight=`" |
| `docs/weighting.md` | `:15-16` | "The optimizers' `weight=` is the residual weight `ω` ... a per-`(mode, order)` scaling" |
| `docs/naming_conventions.md` | `:40-44` | the collision of `weight=` with the edge weights (the fit's weights are `block_weight` and `full_weight` now) |
| `docs/naming_conventions.md` | `:220` | `pack_sample`/`pack_data` (`pack_data` deleted in K1; `pack_sample` goes in K5) |

(`fitting_and_optimization.md:253-263` describes `SamplingKind`, deleted in K0: P19's already.)

### 9.9 What the texts commit the build to (not prose; for the implementer and the reviewer)

1. `jets.py`: the seven spans of §9.1.7 cut, `_taylor_block_weight` of §9.1.5 in place of the two helpers, the module
   docstring's three edits, `__all__`, `_metric`'s sentence; `jets.py`'s doctests pass (`data_metric`'s, and the three
   deleted functions' own, go with them); the Taylor block weight bitwise as before (the battery; the tests).
2. `t3toolbox/fitting.py`: four names out of the import, `__all__` and the module docstring; `import t3toolbox` and
   `from t3toolbox.fitting import *` work; `hasattr(t3toolbox.fitting, name)` is false for the four.
3. The 22 lines of §9.3, by `subs.py --apply`, nothing else in those six files.
4. `signature_style.md` per §9.5; the page's doctest step passes (it has no `>>>`).
5. The scan exits 0: every site left is a KEEP of §9.6.

### 9.10 Read as the first reviewer of §5 and §7 (what I corrected)

- **§5's substitution** wrote "pass the kind's data metric, ``probe_data_metric(order, r, block_weight, full_weight,
  minibatch_scale)`` (or ``batch.data_metric(r)``), which is ``r`` itself with no weights and no scale". It does not fit:
  the lines are 119 and 120 columns today, and the call with its five arguments is 30 columns longer, so every one of
  22 lines would force a re-fill of its paragraph to the end. §9.3 names the batch's method first and the kind's
  function by its name (P5-1): every line gets shorter, nothing moves.
- **§5 listed `uniform_tucker_tensor_train.py`** among the modules to change: it has no such line (§9.3).
- **§5's `t3toolbox/fitting.py` list** was written for part 5 but part 4 wrote it already (§8.8.2, its two transitional
  clauses aside): part 5 only cuts (§9.2).
- **§5's "carried" sentence on `_metric`**: settled as it says; the callers' sentence is §9.1.6.
- **§5's added paragraph** ("in its paragraph ``kind`` says ... `prepare_derivative_data` leaves the list") is §9.1.1;
  "the paragraph on the one-weight functions goes (part 4 will have reduced it)" is §9.1.3; "No other text written by
  part 3 names them" holds but for one text it did not foresee: `_taylor_weight`'s parameter comment and its message
  (§9.1.5), which predate part 3.
- **§7's items** are all built (parts 3 and 4); none is left for part 5. The "**The batch's one weight**" paragraph it
  names was reduced by part 4 (§8.4.2) and goes here (§9.1.3).


### 9.11 The prose review's findings, folded (round 1, `K1_part5_PROSE_REVIEW_r1.md`; the tenth implementer)

These supersede the texts above where they differ.

**Finding 1, and §9.4 corrected.** §9.4's "Part 5 changes nothing in these modules" is wrong for `backend/fitting.py`,
which loses one clause. Before (`t3toolbox/backend/fitting.py:384`):

```text
    (``pack_if_ragged``, as the engine does; a later slice ends it), then both are masked by selection on the last
```

After (the line shortens; nothing re-filled):

```text
    (``pack_if_ragged``, as the engine does), then both are masked by selection on the last
```

**Finding 5.** Before (`t3toolbox/backend/jets.py:19`), the line's word "still" goes (the line shortens; nothing
moves):

```text
``apply_*`` functions (and :py:func:`entries_data_metric`); the other functions that depend on it still take ``kind``
```

After:

```text
``apply_*`` functions (and :py:func:`entries_data_metric`); the other functions that depend on it take ``kind``
```

**Finding 6: §9.1.6's After replaced** (`:961` to the end of the docstring, re-filled; the divisor is the
converters'):

```text
    for either weight and 1 for ``gamma``. It checks nothing: its callers check (the engine on entry; the metrics
    and the dual-jet converters of this module, the converters' divisor being ``_metric`` of ones, the diagonal of
    ``M``; the oracle's two sums of the data). Values in a packed ``r_X``'s padding come back multiplied by the
    weights; masking them is the caller's (the engine's, by a product; the oracle's, by selection).'''
```

**Finding 9 (and the orchestrator's ruling): §9.5's After, lines `:102` to `:106` replaced** (the point's comment as
the exemplar writes it; `gamma` is the scale, not a weight; `:99` to `:101` and the block as in §9.5):

```text
  not data- or parameter-space objects keeps `len` first, with no type. The point of a corewise call is
  `X` (`# the point: X, (tucker_cores, tt_cores)`); a manifold frame and its centers `Vc` take a role and no type
  (the frame is not in its own `X`), and the two weights take no type (a weight is not an element of `Y` or `Y*`:
  the diagonal of `M` is `gamma * block_weight**2 * full_weight**2`). A transpose at a frame returns `X*` in a
  tangent's container, before the projection. The exemplar is `backend/probing.py`'s `t3_probe_corewise_transpose`:
```

**The `typ.Any`s (decision 77, the orchestrator's ruling on the build notes):** annotations only, listed in
`K1_part5_PLAN.md` §5; `_prepare_derivative_data`'s header in the grouped layout. **The tests' texts (§9.6)** gain the
two re-bases made independent (rulings 2) and the new refusal rows (finding 2).
