# D2: tv_orthogonal_gauge_projection

## 1. Docstring

```python
    """Orthogonal projection of variations onto the gauged subspace, in coordinates.

    Each Tucker variation loses its component along the rows of its down core,
    ``V_i - (V_i D_i^T) D_i``. Each TT variation except the last loses its component along its
    left core, ``H_i - L_i (L_i^T H_i)``, where ``L_i^T H_i`` contracts the first two axes. The last
    TT variation is unchanged. The result satisfies the gauge conditions ``D_i V_i^T = 0`` and
    ``L_i^T H_i = 0``, and is the nearest gauged variations in the Euclidean norm of the arrays.
    The up and right cores are not used.

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.backend.algebra.fv_conversions as fvc
    >>> import t3toolbox.backend.algebra.fv_operations as fvo
    >>> import t3toolbox.backend.algebra.tv_operations as tvo
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((6, 7, 5), (3, 4, 3), (1, 2, 3, 1))
    >>> frame, _ = fvc.t3_orthogonal_representations(x.data)
    >>> v = fvo.fv_variations_randn(fvo.fv_variation_shapes(frame))     # raw: not gauged
    >>> print(bool(tvo.tv_gauge_residual(frame, v) < 1e-8))
    False
    >>> pv = tvo.tv_orthogonal_gauge_projection(frame, v)
    >>> print(bool(tvo.tv_gauge_residual(frame, pv) < 1e-12))
    True
    >>> dot = lambda a, b: sum(np.sum(p * q) for p, q in zip(a[0] + a[1], b[0] + b[1]))
    >>> r = (tuple(a - b for a, b in zip(v[0], pv[0])), tuple(a - b for a, b in zip(v[1], pv[1])))
    >>> print(bool(abs(dot(r, pv)) < 1e-10))                  # v - pv is orthogonal to pv
    True

    The frame must be orthonormal (``D_i D_i^T = I``, ``L_i^T L_i = I``). This is not checked here,
    and for any other frame the result is not gauged. The projection changes the tangent vector
    ``tv_to_dense(frame, variations)``. To enforce the gauge and keep the tangent vector, use
    :py:func:`tv_oblique_gauge_projection`. It is idempotent, and leaves gauged variations unchanged.

    With ``shared_data`` (:py:func:`~t3toolbox.backend.algebra.sharing.fv_shared_frame_data`), the
    result is then tied across each sharing group, giving the orthogonal projection onto the tied
    gauged subspace. Uniform twin:
    :py:func:`~t3toolbox.backend.algebra.utv_operations.utv_orthogonal_gauge_projection`.
    """
```

## 2. Verification

- Example run with `PYTHONPATH=/home/nick/repos/T3Toolbox .../envs/t3toolbox/bin/python -m doctest d2/doc.txt` (the `>>>` lines of the docstring in a scratch file): no output, passed. The file is `/tmp/claude-1000/s/525195514197/scratchpad/doctrial/d2/doc.txt`.
- Idempotence, "last TT variation unchanged", and "differs from the original tangent" (`tv_to_dense` not allclose) were run (`d2/t.txt`, passed) but are stated in prose, not in the shown example.
- Stack-awareness: run on `stack_shape=(2,)` (`d2/u.py`): residual shape `(2,)`, both below 1e-12.
- Non-orthonormal frame (D scaled by 2): residual after projection 0.42, 0.35, i.e. not gauged. Run, not only read.
- "Nearest in the Euclidean norm", formulas, "up/right unused": read from the body (einsums are plain orthogonal projectors when D D^T = I, L^T L = I; the orthogonality of the residual was run). `shared_data` sentence: read from the body and from the existing docstring; I did not run the tied case (sharing.py has its own doctest of it).
- The `shared_data` claim "orthogonal projection onto the tied gauged subspace" is carried over from the existing docstring, unchecked by me.

## 3. Notes on the guidelines

- Principle B (first sentence stands alone) vs D (formula): the first sentence says "orthogonal ... in coordinates" and the formula follows. "Orthogonal" is ambiguous in this library (orthogonal frame vs orthogonal projection); the glossary needs "coordinate-orthogonal" to distinguish. I kept "in coordinates", unsure it is enough.
- D says to refer to arguments by name and not restate shapes. I did that. But the formula `L_i^T H_i` needs a statement of which axes contract, which is a shape fact. I gave it in a clause. Unclear whether that violates D.
- E "best example checks the defining identity": the definition is a projection (gauged, and residual orthogonal to the result). That took four lines of setup plus a lambda. Guideline "keep setup short" fought with "check the identity". I kept three checks (not gauged before, gauged after, orthogonality). Dropped idempotence to the prose.
- E: no one-line way to build variations at a frame. `fv_variations_randn(fv_variation_shapes(frame))` is the shortest I found; a public frontend path (`T3Tangent`) would read better but is a different function. This is a gap in the library, not the guidelines.
- F (preconditions) wanted: orthonormal frame is a precondition, and the backend does not check. I verified the failure by running it. F says "what the result means when a property does not hold": I said "not gauged", which is all I know.
- G: neighbour is the oblique projection; one phrase. Placed in the same paragraph as F because it fits the "changes the tangent vector" fact. Order says "properties and neighbours" after "must be true"; I merged them to avoid short paragraphs.
- H: only the twin and the oblique are linked. No link to a page on gauge conditions; `docs/frame_variations.md#gauge-conditions...` exists and would be right, but docstrings here use `:py:func:` links and I did not know if a docs-page link is idiomatic. Left out.
- Left out: that applied after a bare transpose it gives the Riemannian gradient (glossary says so). Belongs in the geometry's `project` docstring and the transposes page. Also left out the numerics history and the T4S equation numbers (47-48).
- "Uniform twin" sentence: kept at the end as the H item.
- Principle C: left the `shared_data` paragraph at three lines since its meaning is not guessable.

Existing docstring problems:
- "Changes the represented tangent vector" is correct but does not say how; it also never says "nearest".
- The condition is written `einsum('...abi,...abj->...ij', L_i, H_i) = 0`, i.e. a code expression; hard to read.
- "(i = 0..d-2)" index claim is right (last TT variation untouched).
- "Default None: unchanged behavior" is history-flavoured wording.
- "Stack-aware" is dropped from mine; the `...` batch handling is visible from the signature comments only if they carried stack shapes. The signature comments here (`# down_tucker_cores`) do not say shapes or stack; this violates signature_style (should be e.g. `len=d, elm_shape=C+(nDi, Ni)`). Not changed, per brief. The `shared_data` comment `# tied post-pass (SF-T3)` describes behaviour, not what it is.
- The return comments `gauged_tucker_variations` fine but lack shape.

Could not determine: whether tied-case claim "contained in the gauged one" always holds (taken on trust).

## 4. Line count

Existing docstring: 13 lines. Mine: 36 lines (including 17 example lines).
