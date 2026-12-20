# Response r1

1. MUST FIX (slab error claims): superseded by the maintainer's ruling. The slab method is removed
   (section, `compress_slabs.py`, table row, landing-page line, API entries incl. `t3_add`). The
   section now says only that `t3svd_dense` / `dense_t3svd` need the whole array and that a T3 can
   be fitted from samples instead, covered by a later page; the table row reads "none".
2. SHOULD FIX (Other formats): changed. The page now says the Tucker core has `n_1 ... n_d` entries
   (exponential in `d`), a tensor train about `N r^2` per mode, so the T3 gains when the Tucker ranks
   are well below the mode sizes; which is smallest depends on the data, so compare; "on this page's
   function, the T3 is smallest" introduces the existing output.
3. SHOULD FIX (caps with a tolerance): changed to "each edge then gets at most the smaller of the two
   ranks, and sometimes less".
4. CONSIDER (`data_size` before compressing): taken. The cap block now prints
   `TuckerTensorTrain.zeros(T.shape, ranks...).data_size` (330), which equals the capped result's
   `data_size`; `get_minimal_ranks` dropped from the sentence (ranks.md link kept); `zeros` linked.
5. CONSIDER (table cells): frontend TT/Tucker cell now "none; convert a T3 (Tensor trains)".
   Backend "Count what is stored" left as `T.size`: the reader of this page has `T`.
