# D1: `T3Tangent.probe_transpose`

## 1. Docstring

```python
        """The transpose ``J^T c`` of the probe map ``J = v.probe(ww)``, as a ``T3Tangent`` at ``frame``.

        Defined by ``<c, J v> = <J^T c, v>`` for every tangent ``v`` at ``frame``, where ``<c, J v>`` sums the
        products of the entries of ``c`` and of ``v.probe(ww, order)``, and ``<., .>`` on tangents is
        :py:meth:`corewise_inner`, the coordinate dot product of the variations. ``c`` has the shape of
        ``probe``'s output.

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.frame_variations_format as bvf
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1))
        >>> frame, _ = bvf.t3_orthogonal_representations(x)
        >>> v = t3m.MANIFOLD.randn(frame)
        >>> ww = tuple(np.random.randn(2, N) for N in (10, 11, 12))         # W = (2,)
        >>> c  = tuple(np.random.randn(2, N) for N in (10, 11, 12))
        >>> JTc = t3m.T3Tangent.probe_transpose(frame, ww, c)
        >>> lhs = sum(np.sum(ci * zi) for ci, zi in zip(c, v.probe(ww)))    # <c, J v>
        >>> print(bool(np.isclose(lhs, JTc.corewise_inner(v))))             # <J^T c, v>
        True

        With ``sum_over_samples=False`` the samples ``W`` are not summed but become the tangent stack
        (``W + K``), one ``J^T c`` per sample; the default sums over ``W``:

        >>> JTc_each = t3m.T3Tangent.probe_transpose(frame, ww, c, sum_over_samples=False)
        >>> print(JTc.tangent_stack_shape, JTc_each.tangent_stack_shape)
        () (2,)

        A stack ``K`` of tangent vectors, as in ``c`` of shape ``W + K + C + (Ni,)``, is carried to the result's
        tangent stack (``K``, or ``W + K``).

        ``c`` carries no metric; for a weighted least-squares gradient pass ``batch.data_metric(r)`` as ``c``.
        The result is the raw transpose, not gauged (``is_gauged()`` is generally False): apply the
        geometry's ``project`` to get an element of the gauged tangent space.

        Raises ``TypeError`` or ``ValueError`` if ``ww`` is not a tuple or list of ``d`` arrays consistent
        with the frame, or if ``c`` does not match ``ww``.

        See Also
        --------
        probe : the map transposed here.
        """
```

## 2. Verification

Docstring text (dedented) saved as `d1.txt` here; `python -m doctest d1.txt` (env python, PYTHONPATH set) printed nothing: passed. Facts checked by running (`t1.py`, `t2.py`): the packed-`ww` call raises TypeError, wrong mode size in `ww` raises ValueError, and `c` with wrong mode size or wrong W raises ValueError (from the sampling engine, "held JtJp_seed"). The result is not gauged (`is_gauged()` False) and `MANIFOLD.project(J).is_gauged()` is True. With K-stacked `c` of shape (2,3,N) the tangent stack is (3,), or (2,3) with `sum_over_samples=False`. Identity holds for a `MANIFOLD.randn` v (gauged); I did not test a non-gauged v, but the code is the bare J^(s)^T so it should hold. `batch.data_metric` claim is taken from the old docstring and the backend docstring, not run. The K-stack paragraph is not a doctest (shapes verified in t2.py only).

## 3. Notes on the guidelines

- Where is the line between "defines it" (D) and "key properties" (G)? The adjoint identity is both the definition and the example; I used it once as definition plus example and skipped G.
- Principle D says not to restate shapes, but "`c` has the shape of `probe`'s output" is the one place `c`'s type needs words (comment `P*⊗V_i` is cryptic). I kept one sentence.
- The jet case (`order`) I could not explain truthfully with a quick example: `probe(ww, order=(1,))` returned plain (2, N) shapes with `ww` unjetted, and I do not know the F/F_in convention well enough. Left out; the old docstring's "jet axes are summed" is unverified by me. It belongs on a jets page, linked.
- The K-stack and the "result is not gauged, use project" paragraphs are F content; the guidelines do not say whether a non-doctest paragraph of shapes may sit between examples, so I wrote it as prose to avoid a second K example.
- Free-form paragraphs vs numpydoc headers: guidelines are silent. The repo uses numpydoc "Raises"/"See Also" sections; I wrote Raises as a sentence (short, with nothing to add) and kept See Also.
- "Raises" would be better with the exact conditions; the `c` mismatch error comes from the engine's internal name (`held JtJp_seed`), which is not user-facing: possible message improvement.
- Left out: the Gauss-Newton gradient formula, the `K` vs `W` batch-order essay, the pointer to `docs/batching_and_stacking.md` §11 (should be a link under H; I dropped it for brevity, arguably a mistake).
- Existing docstring issues: "sum_over_samples=True == Σ_W sum_over_samples=False" is cryptic; "X*, in a T3Tangent ... before the projection" mixes types and behaviour; it calls the result "an element of X*" yet returns a T3Tangent (an element of X): that duality language is the library's, I avoided it. The static-method nature (no `self`) is not signalled in the name; a user may look for `v.probe_transpose`.
- Signature: the `[K]` return comment ("tangent stack [W]+[K]") is fine; `frame` has no comment (name+annotation suffice).

## 4. Line counts

Existing docstring: 71 lines (lines 760-830 of manifold.py). Mine: 43 lines (including the blank lines and quotes).
