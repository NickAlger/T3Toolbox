# Response r2

7. SHOULD FIX, done. The sentence now reads: "On those cores the weighted norm depends only on the
   tensor, for the singular values and their powers, provided no zero singular value is kept (the
   reciprocal needs this, as shown below)". The paragraph before the `x + x` block now says that a
   lossless `t3svd` keeps redundant rank with singular values that are zero (zero-padded input) or
   round-off small (`x + x`), that their reciprocals are infinite or huge and the weighted norm then
   raises or means nothing, and to round with a tolerance first when the ranks may be redundant.
   The `x + x` block stays as it was. I did not add a code block for the zero-padded case: the
   failure there is a `LinAlgError` from the SVD inside the norm, which may differ between
   BLAS builds, so the prose states it without printing it.

Guard: "ok" in all four check runs.
