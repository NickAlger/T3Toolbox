# Critique r2: docs/howdoi/compress.md

Guard: "ok" in all four check runs (t3toolbox env and tttt env, each against the main and branch
exports).

## Earlier findings

1. MUST FIX (slab bound): superseded by the maintainer's ruling. Checked that the method is gone:
   no slab section, program or table row; `examples/howdoi/compress_slabs.py` does not exist and no
   page links to it; `t3_add` is gone from the backend section and the API reference; See also has
   nothing about it; the writer_notes landing entry links only to the new section. "When the array
   does not fit in memory" now says, in three sentences with no method, bound or recipe, that
   `t3svd_dense` / `dense_t3svd` need the whole array and that a T3 can be fitted from samples
   instead, on a later page. The table row reads "none; fit a T3 from samples instead" / "none".
   Done.
2. SHOULD FIX (Other formats): fixed. The new text (Tucker core `n_1 ... n_d`, exponential in `d`;
   TT about `N r^2` per mode; the T3 gains when Tucker ranks are well below the mode sizes; which
   is smallest depends on the data; "on this page's function, the T3 is smallest") agrees with the
   runs on both exports: Tucker smallest on (10, 11, 12) and (30, 31, 32), TT smallest on (6,)*6 at
   `1e-8`, T3 smallest on the page's (20, 21, 22, 23) and on (8,)*5.
3. SHOULD FIX (caps with a tolerance): fixed. "at most the smaller of the two ranks, and sometimes
   less" matches both exports: `rtol=1e-8, max_tucker_ranks=3` gives TT (1,3,5,5,1) against
   (1,5,6,5,1) for the tolerance alone and (1,3,9,23,1) for the cap alone.
4. CONSIDER (`data_size` before compressing): taken; the `zeros(...).data_size` line prints 330, equal
   to the capped result's, on all four runs.
5. CONSIDER (table cells): taken for the TT/Tucker cell; `T.size` kept with a sound reason.

## New findings

None. The changed passages are accurate, and no MUST FIX or SHOULD FIX remains. (A nit you may
take or leave: line 140 is longer than the rest of the source; it does not affect the rendered page.)

VERDICT: SIGN OFF
