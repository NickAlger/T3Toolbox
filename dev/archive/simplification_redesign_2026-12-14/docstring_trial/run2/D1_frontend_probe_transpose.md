# D1: T3Tangent.probe_transpose

## 1. Docstring (signature unchanged)

```python
        """Transpose of :py:meth:`probe` with respect to the tangent's coordinates: ``J^T c``, as a :py:class:`T3Tangent` at ``frame``.

        ``probe`` maps a tangent ``v`` at ``frame`` to ``z = J v``, one vector per mode. Here ``c`` has the shape of ``z``, and the
        result ``J^T c`` is defined by ``<c, J v> = <J^T c, v>`` for every ``v``, where the left pairing is the sum over all
        entries and slots, and the right is :py:meth:`corewise_inner` (the plain sum over the coordinates). No metric is applied
        to ``c``; for the gradient of a weighted least-squares fit pass ``batch.data_metric(r)``, which is ``r`` itself.

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.frame_variations_format as bvf
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1))
        >>> frame, _ = bvf.t3_orthogonal_representations(x)
        >>> v = t3m.MANIFOLD.randn(frame)
        >>> ww = tuple(np.random.randn(2, n) for n in (10, 11, 12))   # 2 probe samples
        >>> c = tuple(np.random.randn(2, n) for n in (10, 11, 12))
        >>> JTc = t3m.T3Tangent.probe_transpose(frame, ww, c)
        >>> lhs = sum(np.sum(a * b) for a, b in zip(c, v.probe(ww)))
        >>> print(np.allclose(lhs, JTc.corewise_inner(v)))
        True

        The result is not gauged, and it is the bare ``J^T``: apply a projection (for example
        :py:meth:`ManifoldGeometry.project`) to get a gradient on the manifold.

        By default the probe stack ``W`` is summed. With ``sum_over_samples=False`` each sample gives its own tangent
        (tangent stack ``W + K``), and the default result is their sum:

        >>> JTc_each = t3m.T3Tangent.probe_transpose(frame, ww, c, sum_over_samples=False)
        >>> print(JTc.tangent_stack_shape, JTc_each.tangent_stack_shape)
        () (2,)
        >>> V = tuple(a.sum(axis=0) for a in JTc_each.variations.tucker_variations)
        >>> print(all(np.allclose(a, b) for a, b in zip(V, JTc.variations.tucker_variations)))
        True

        An optional tangent stack ``K`` in ``c`` (``W + K + C``) passes through to the result.

        Raises ``ValueError`` if ``ww`` is inconsistent with ``frame`` (:py:func:`~t3toolbox.backend.sampling.packing.check_vectors`),
        or if ``c`` does not match the shape of ``probe(ww, order)``. For repeated calls at one frame in a solver, see
        :py:func:`~t3toolbox.backend.sampling.probing.tv_probe_transpose`.
        """
```

## 2. Verification
Docstring text (de-indented) saved as `D1_doc.txt`, run with `python -m doctest D1_doc.txt` (t3toolbox env, PYTHONPATH set): no output, passed. Checked by running: result is not gauged (`is_gauged()` False), `probe_transpose` returns a tangent whose frame is `frame`; a wrong-length `ww` raises ValueError (check_vectors); a `c` with wrong W length raises ValueError (from sampling_variables). Read in code: the method just calls `check_vectors` then `probing.tv_probe_transpose`. Not run: the `order` (jets) case and K-stacked `c`; I say only that K passes through (the old doctest ran it; the body does not special-case it).

## 3. Notes on the guidelines
- The reader of a static method wants the defining identity first; the guidelines (E, F, "most useful example checks the defining identity") fit this well, and the identity doubles as the definition of "transpose" with respect to coordinates, which the old text tried to say with Y, Y*, X*.
- Tension B vs. G/H: the old docstring carried much (jets, Y/Y*, GN gradient). I dropped jets (pointer via "shape of probe(ww, order)"), Y/Y*, and the "why K" prose. Jets belong in `probe`'s docstring; the K-stack story in batching_and_stacking.
- Unclear: whether a "Raises" line should be a plain paragraph (no numpydoc headings) at the end, or earlier. I put it last. The second raise (c shape mismatch) is a ValueError raised deep in sampling_variables with a message about JtJp_seed, which is unhelpful to a caller; a check_vectors-style check on `c` would be better (library, not docs).
- I wanted to say "this is the gradient of 0.5||probe - data||^2 after projection" but did not verify it, so left it as "pass data_metric(r)".
- Unable to determine: what `order`/jets do for `c` (F axes summed, as the old docstring claimed). Not checked.
- Existing docstring problems: (a) docs/batching_and_stacking.md section 11 talks of `sum_over_probes`, with `False` the default; the method has `sum_over_samples=True` default. Stale page, so I did not link it. (b) "sum_over_samples=True == sum_W sum_over_samples=False" is notation, not a statement a reader can parse. (c) says "X*" while the result is returned as a T3Tangent; I replaced it by the explicit corewise pairing. (d) says "see Also probe" but does not link the backend function.
- Signature: left as is. The `X*` return comment is arguably right in the mathematics but a reader cannot decode it without the glossary; not changed (one signature at a time).

## 4. Line count
Existing docstring: 71 lines (body from the opening line to the closing quotes). Mine: 40 lines.
