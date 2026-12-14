# D3 probe_rescale_coordinates

## 1. Docstring (signature unchanged)

```python
    """
    Change the coordinates of a probe sample: the inputs are multiplied by ``scales``, the data divided by them.

    Coordinate ``j`` of mode ``i`` of every slot of every input jet in ``sample`` is multiplied by ``scales[i][j]``.
    The data ``y[i]``, a vector in mode ``i``'s coordinates, is divided by ``scales[i]``. Fit to the result and you
    recover the tensor in the new coordinates: if ``x`` has the data ``y`` at the sample, then ``x'`` has the data
    returned at the returned sample, where ``x'(scales * w) = x(w)``. Map the fitted ``x'`` back with
    :py:func:`t3_unscale_coordinates` (or :py:func:`ut3_unscale_coordinates`, or the tensor's ``unscale_coordinates``
    method), with the same ``scales``. Rescaling is not neutral for a least-squares fit: it reweighs the components
    of each mode's residual.

    ``sample``, ``y`` and ``scales`` are tuples or lists of ``d`` arrays, paired mode by mode (a ``ValueError`` if the
    counts differ). ``y`` must lead with the jet axes ``F`` exactly; ``order`` is read only to check that, since the
    change of coordinates acts on the mode axis whatever the jets. Packed (uniform) arrays raise a ``TypeError``: rescale
    ragged, then pack. Each result is in the lower floating precision of the arrays it meets, and on jax if any input is.

    The widths of ``scales`` are not checked here. A scale of length 1 is broadcast over its mode, and a zero scale
    divides the data by zero. Call :py:func:`check_coordinate_scales` first to get an error instead (the frontend's
    :py:func:`t3toolbox.fitting.probe_rescale_coordinates` does).

    For the apply kind, whose data do not change, use :py:func:`apply_rescale_coordinates`. To rescale the jet
    variables (the lengths of the probed lines) instead of the mode coordinates, use :py:func:`probe_rescale_direction`.

    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.data_preparation as prep
    >>> import t3toolbox.backend.sampling.probing as probing
    >>> import t3toolbox.backend.algebra.t3_constructors as t3_constructors
    >>> import t3toolbox.backend.algebra.t3_conversions as t3_conversions
    >>> np.random.seed(0)
    >>> shape = (4, 5, 6)
    >>> x = t3_constructors.t3_corewise_randn(shape, (2, 3, 2), (1, 2, 2, 1))
    >>> ww = [np.random.randn(7, N) for N in shape]
    >>> y = probing.dense_probe(t3_conversions.t3_to_dense(x), ww)
    >>> scales = [10.0 ** np.random.randn(N) for N in shape]
    >>> ww2, y2 = prep.probe_rescale_coordinates((), ww, y, scales)
    >>> x2 = (tuple(B / s for B, s in zip(x[0], scales)), x[1])     # x in the new coordinates
    >>> y_of_x2 = probing.dense_probe(t3_conversions.t3_to_dense(x2), ww2)
    >>> print(all(bool(np.allclose(a, b)) for a, b in zip(y2, y_of_x2)))
    True

    Mapping back with the same ``scales`` recovers ``x``:

    >>> x_back = prep.t3_unscale_coordinates(x2, scales)
    >>> print(all(bool(np.allclose(a, b)) for a, b in zip(x_back[0], x[0])))
    True
    """
```

## 2. Verification
Docstring text saved to a scratch .txt, run with `python -m doctest` in the t3toolbox env: no output (passed), and the
indentation-stripped text is what is above. Claims checked by reading code: `_scaled` multiplies/divides the last axis
and takes the lower float precision (dtype helper); `_require_same_count` gives the ValueError on count mismatch;
`_require_probe_data` checks `y` leads with F; scale widths unchecked (broadcast) per `check_coordinate_scales`'s docstring and `_scaled`;
`x'(scales*w)=x(w)` is shown by the first example. The `probe_rescale_direction` pointer: read its sibling
`apply_rescale_direction` (scales jet slots by 2**k etc.), not run for probe.

## 3. Notes on the guidelines
- Neighbour: the guidelines say to name the confusable function. Here there are two (the apply twin, and the "direction" function whose name differs only in one word); I named both with a phrase each.
- "Brevity" vs "says what can go wrong": the old docstring packed ~10 facts into one paragraph; I split into paragraphs, one theme each, and dropped the Raises section (TypeError/ValueError kinds) in favour of a few words. Unclear whether the guidelines want an exhaustive raises list; I judged the reader needs only the ones they can trip over (count mismatch, packed input, unchecked widths).
- Dropped: the old description of the error names `unpack_vectors` / `PackedVectors.unpack()` (the error message says it itself); full list of TypeError triggers (belongs in tests); `X` stack meaning of y's axes (the signature has it); the "Parameters/Returns" sections (format rule: no headings; signature carries types).
- Kept the old example almost unchanged; it already checks the defining identity. I changed the second check to compare all Tucker cores, not just one. No jets example: jets add little to this function (acts on the mode axis only); stated in prose instead.
- Unclear: "how it came to be" rule vs mentioning that the frontend calls the checker; I kept it as a current fact.
- Unclear: the guidelines do not say whether backend docstrings should say what the frontend counterpart is; I linked `t3toolbox.fitting.probe_rescale_coordinates`.
- Could not determine: why "the lower floating precision" rule exists; stated as is. Did not verify jax behaviour by running.
- Old docstring issues: "(the map is linear in the input, so the input jet of the rescaled inputs is the input jet rescaled, slot by slot)" is a justification, not needed; "One positive scale per coordinate" in Parameters: positivity is not checked and a zero is allowed, so the old text both requires and tolerates it.
- Signature: left unchanged. The `scales` comment describes behaviour ("coordinate j ... times scales[i][j]"), which signature_style says belongs in the docstring; a stricter signature would be `# len=d, elm_shape=(Ni,)`. Return comment wraps awkwardly but is fine.

## 4. Line counts
Existing docstring: 86 lines (618-703). Mine: 44 lines (incl. blank lines and example).
