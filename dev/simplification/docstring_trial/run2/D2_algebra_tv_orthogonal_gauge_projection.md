# D2: `tv_orthogonal_gauge_projection`

## 1. Docstring

Signature: no change proposed. (The `shared_data` comment, "tied post-pass (SF-T3)", describes behaviour and uses the
undefined tag "SF-T3"; under signature_style it would be `# SharedFrameData`-ish or nothing. I left it, since the
annotation already says the type, but see notes.)

````python
    """Nearest gauged variations: remove from each variation core its component along the frame's core.

    Each Tucker variation ``V_i`` loses its part along the rows of ``D_i``, and each TT variation ``H_i``
    (all but the last) loses its part along ``L_i``. The result satisfies the gauge conditions
    ``D_i V_i^T = 0`` and ``L_i^T H_i = 0`` (``L_i`` contracted over its left rank and Tucker axes), and it is
    the closest such variations to the input in the Euclidean norm on the core entries. Gauged variations are
    unchanged, and the last ``H`` is passed through.

    The represented tangent vector changes. To gauge without changing it, use
    :py:func:`tv_oblique_gauge_projection`. Applied to a raw adjoint, this projection gives the Riemannian
    gradient (see :doc:`/frame_variations` for the gauge conditions).

    The frame must be orthogonal (``D_i`` orthonormal rows, ``L_i`` left-orthogonal); otherwise the result is
    not gauged and not a projection. This is checked by the frontend (``ManifoldGeometry.project``), not here.
    Only ``D`` and ``L`` are read. ``frame`` has stack ``C`` and ``variations`` have ``K + C``.

    With ``shared_data`` (from :py:func:`~t3toolbox.backend.algebra.sharing.fv_shared_frame_data`), the
    result is then tied by :py:func:`~t3toolbox.backend.algebra.sharing.fv_share_tucker_variations`, giving the
    nearest variations that are both gauged and tied across the groups of shared Tucker factors.

    Uniform twin: :py:func:`~t3toolbox.backend.algebra.utv_operations.utv_orthogonal_gauge_projection`.

    >>> import numpy as np
    >>> import t3toolbox.frame_variations_format as fvf
    >>> import t3toolbox.backend.algebra.tv_operations as tvo
    >>> np.random.seed(0)
    >>> frame = fvf.T3Frame.random_orthogonal((6, 7, 8), (3, 4, 3), (1, 2, 3, 1))
    >>> raw = fvf.T3Variations.randn(frame.variation_shapes)      # arbitrary, not gauged
    >>> gauged = tvo.tv_orthogonal_gauge_projection(frame.data, raw.data)
    >>> print(float(tvo.tv_gauge_residual(frame.data, raw.data)) > 1e-3)
    True
    >>> print(float(tvo.tv_gauge_residual(frame.data, gauged)) < 1e-12)
    True

    It is idempotent, and the dense tangent vector changes:

    >>> again = tvo.tv_orthogonal_gauge_projection(frame.data, gauged)
    >>> print(all(np.allclose(a, b) for a, b in zip(gauged[0] + gauged[1], again[0] + again[1])))
    True
    >>> print(np.allclose(tvo.tv_to_dense(frame.data, raw.data), tvo.tv_to_dense(frame.data, gauged)))
    False

    The removed part is orthogonal to every gauged variation (here a second, random one), which is what makes
    this the orthogonal projection:

    >>> other = tvo.tv_orthogonal_gauge_projection(frame.data, fvf.T3Variations.randn(frame.variation_shapes).data)
    >>> removed = [r - g for r, g in zip(raw.data[0] + raw.data[1], gauged[0] + gauged[1])]
    >>> print(bool(abs(sum(np.sum(x * o) for x, o in zip(removed, other[0] + other[1]))) < 1e-10))
    True
    """
````

## 2. Verification

Examples put in `d2_alg_tvogp.txt` (same directory; the docstring's `>>>` lines with blank-line separators, indentation
removed) and run with `PYTHONPATH=/home/nick/repos/T3Toolbox /home/nick/miniconda3/envs/t3toolbox/bin/python -m doctest d2_alg_tvogp.txt`: no output, passed. (The scratch file also holds one extra check, `gauged[1][-1]` equals `raw.data[1][-1]`, which also passed; the prose "last H is passed through" rests on that and on the code.)

Checked by running: stacked call (frame stack `(2,)`, variations stack `(5, 2)`) returns shapes `(5,2,2,6)` etc. and gauge residual ~4e-16, so "frame has stack C, variations K+C" holds. Checked by reading: only `D` and `L` are read (U, R unused); the last `H` and `L[-1]` are untouched; the formula is `V - (V D^T) D` and `H - L (L^T H)` (so correct as a projection exactly when D has orthonormal rows and L has orthonormal columns after merging its first two axes); the `shared_data` path is `fv_share_tucker_variations`, whose own docstring says it is an orthogonal projection onto the tied subspace and that the tied subspace lies inside the gauged one (so composition is the projection onto the tied gauged subspace). I did not run a tied example (the sharing module has one); the "nearest ... tied" sentence rests on those docstrings plus the old docstring's claim, not on my own run. "Safe-mode check is in `ManifoldGeometry.project`": read in `manifold.py` (`_require_orthogonal_frame`).

## 3. Notes on the guidelines

- Unclear: how much of the gauge conditions to state. Aim E (define) wants the conditions; B (brevity) and "one home" want them in `frame_variations.md`. I stated them in one line, since the function is defined by them, and linked the page.
- Index convention. The code's `L_i^T H_i` contracts over left rank and Tucker axes (`'...iaj,...iak->...jk'`); the existing docstring wrote it as an einsum string. I wrote it in words in parentheses; this is clumsy. The mathematics-first alternative is to define the pair of conditions once in the glossary and cite them. Guidelines do not say whether a docstring may lean on the glossary for notation.
- Conflict: aim H (key properties) and G (what must hold) versus B. Idempotence, closest-point, and "changes the represented tangent" all feel like key properties. I kept the three that a caller could trip on or use (changes the tangent, idempotent, orthogonality/nearest), and cut "gauged input unchanged" to one clause. Examples ended up carrying 3 properties; each example "teaches one thing" ran against "Two to five blocks", so I merged setup and gauge check into the first block and used two further short blocks.
- "Neighbours": the oblique twin is the obvious confusion; one sentence plus link. The uniform twin link is the last paragraph; the guidelines call it a link readers follow, but it adds little for most readers.
- The `shared_data` paragraph: the guidelines say an argument whose meaning the signature does not give deserves a sentence. I wrote one, but the "tied" concept (groups of shared Tucker factors) is defined elsewhere (sharing docs); I did not find a docs page to link for it, only the backend function. Needs a glossary entry or docs link; I could not determine which page is intended for users.
- Left out: the history-flavoured parts of the old docstring ("Default None: unchanged behavior" is how-it-came-to-be); that tied subspace is contained in the gauged one (a proof detail, belongs in `sharing` docs); the "SF-T3" tag; why the last H is unconstrained (the gauge freedom lives on d-1 interior bonds; a design note).
- Could not determine: whether the gauge projection "applied to a bare adjoint gives the Riemannian gradient" is true for every frame/metric; I took it from `manifold.py` and the glossary (orthogonal frame, standard metric) and softened it to "Applied to a raw adjoint". If the maintainer wants it as a stated fact it should be checked in the fitting docs. Also the "coordinate-orthogonal" phrase in the glossary is the same thing as "Euclidean norm on core entries"; I used the latter.
- Signature comments: the argument annotations are verbose nested tuples, identical across the module; fine. `shared_data`'s comment "tied post-pass (SF-T3)" says what it does, not what it is, against signature_style; I did not change it (one signature at a time) but suggest `# SharedFrameData for frame` or no comment.
- Existing docstring issues: it says "for an orthogonal frame" as a property of the result, which hides that orthogonality is the precondition (result is wrong otherwise). "Uniform twin" is fine. Mild: "Changes the represented tangent vector" with no explanation of why that is the point.
- Example detail: `float(tvo.tv_gauge_residual(...))` is printed as a bound check rather than a number; the raw residual `> 1e-3` check is just to show the input was truly ungauged.

## 4. Line count

Existing docstring: 13 lines. Mine: 45 lines (22 prose, 23 examples incl. blank lines and text).
