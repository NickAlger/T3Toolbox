# D3: probe_rescale_coordinates

## 1. Docstring (text; indent 4 spaces in source, inside triple quotes)

```
    Rescale the coordinates of each mode of a probe sample: inputs times ``scales``, data divided by them.

    Coordinate ``j`` of mode ``i`` of every slot of every input jet is multiplied by ``scales[i][j]``, and
    ``y[i][..., j]`` is divided by it. A tensor ``x'`` fitted to the rescaled sample is the wanted tensor ``x`` in the new
    coordinates: ``x'`` probed at the rescaled inputs gives the rescaled data. So this **changes the unknowns**, and
    :py:func:`t3_unscale_coordinates` (or ``ut3_unscale_coordinates``, or the tensor's ``unscale_coordinates`` method),
    called with the same ``scales``, turns the fitted ``x'`` back into ``x``. It also reweighs the loss, since each mode's
    residual is divided by its scales.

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

    ``sample``, ``y`` and ``scales`` are tuples or lists with one array per mode, of the same length (``ValueError``
    otherwise); ``y`` must lead with the jet axes ``F`` exactly. A single packed array raises a ``TypeError`` naming
    :py:func:`~t3toolbox.backend.sampling.packing.unpack_vectors`: prepare the data ragged, then pack. **The widths and
    values of ``scales`` are not checked:** a scale of length 1 is broadcast over its mode and a zero scale divides the data
    by zero. Call :py:func:`check_coordinate_scales` first for the error (the frontend's
    :py:func:`t3toolbox.fitting.probe_rescale_coordinates` does). The result is in the lower precision of the arrays given,
    and on jax if any of them is.

    For the apply kind, whose data do not change, see :py:func:`apply_rescale_coordinates`.
```

## 2. Verification
Doctest run on the text above in `d3.txt` (same directory): `python -m doctest d3.txt` printed nothing (ok). Also ran by hand: a length-1 scale broadcasts (inputs times 2, data divided by 2); a wrong count of scales raises ValueError. Paired-count ValueError, TypeError for packed arrays, no checking of widths/values: read from the body (`_require_ragged`, `_require_same_count`, `_scaled`). The "lower precision / jax" claim I took from the existing docstring and did not run.

## 3. Notes on the guidelines
- Guidelines D vs the existing Parameters/Returns/Raises sections: D says types live in the signature, so I dropped Parameters and Returns. Raises is the one thing F says a reader cannot find by trying, but a full Raises list (order not a tuple of ints, member not an array, negative jet entry...) is code-reading detail; I kept only the errors a caller can plausibly hit and gave them in a sentence. Unclear how complete an error list should be.
- No section headings: guidelines list contents and order, but not whether numpydoc headings (Parameters, See Also, Examples) are still wanted. I wrote plain prose with one inline link; the "See Also" became one sentence (H). If the Sphinx pages need headings, say so.
- "Show it" says an example confirms the definition, but the example sits mid-docstring, before F. Followed the stated order (summary, definition, example, preconditions, links).
- The existing sample data are probe data with y vectors per mode; I did not restate shapes (D). A reader may wonder what F and `order` mean; the signature comments say it. `order` is not mentioned at all in my prose (it only validates y); I left that out as implementation detail, though a reader might ask why the argument exists.
- Left out: the "linear in the input, so jets rescale slot by slot" reasoning (why; design note), the existing See Also entries t3/ut3 unscale beyond a mention, probe_rescale_direction (the neighbour most easily confused: G wants it named with the difference; I omitted it, but arguably should add "rescales jet variables, not coordinates").
- G (properties): the invariance "fit then unscale gives x" is in the definition; round-trip example (unscale back) was cut for brevity.
- Not determined: whether jets with nonempty `order` are tested for the rescale; I did not run a jet example.
- Existing docstring: nothing wrong found; it is long and repeats Raises detail and the apply-kind rule at length.

## 4. Lines
Existing docstring: 86 lines (618-703). Mine: 35 lines.
