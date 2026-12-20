# The dense reference and the annotated form: decided and applied (2026-12-19)

**Decided: (a)**, by the maintainer on 2026-12-19 ("allow Spec in the reference and use annotations there"). The conversion is applied,
the guard allows exactly `Spec` in annotations, and the patch file is removed. The whole suite in test mode showed 75 findings more than
the conversion's own runs had: two tests of `tests/test_sampling_definitions.py` passed, to functions that do not read them, a `y` made
for another jet shape and coordinates of another frame; the tests now pass arguments that fit. Test mode's list went from 216 keys to 21.
The rest of this page is the record of the question.

`backend/reference/sampling_definitions.py` is the one file of the sampling layer still in the comment form. Part B6c converted it and then
put it back, because the conversion needs `from t3toolbox.backend.base.type_patterns import Spec`, and the reference's own guard refuses it:
`tests/test_sampling_definitions.py`, `TestStructure::test_the_module_calls_nothing_of_the_library_but_the_dense_functions`, allows only
`from ...base.common import *` and the three `dense_*` functions.

**The conversion is kept**: `b6c_reference_annotations.patch` beside this page (it applies to the commit this page was added in; later, the
reference file is unchanged until B8, so it should still apply). 38 public signatures; unreadable comments 176 to 9; the file grows from about
3,920 to 5,002 lines.

**What `Spec` would bring into the reference**: a frozen dataclass whose making runs the language's reader once per annotation at import (it
refuses a field that cannot be read). No call is matched: there is no `match_types` in the module. The reference already reaches the parser at
run time through the three `dense_*` functions, which parse since B6b.

**Whatever is decided, eight signature comments of the reference are false today** (found by stating them and running test mode; the patch
corrects them):

1. `y`: "z's shape exactly: probe len=d, F+W+(Ni,)": it also has `z`'s open legs, and for apply and entries it is one array.
2. Every variable's return omits the open legs. `mu`, `mu_R_dot`, `mu_dot` carry the left; `nu`, `nu_L`, `nu_L_dot` the right; `eta`, `eta_D`,
   `eta_D_dot`, `xi_tilde`, `xi_tilde_dot` both; `mu_tilde`, `mu_tilde_dot` the right; `nu_tilde`, `nu_L_tilde`, `nu_L_tilde_dot` the left;
   `eta_tilde`, `eta_D_tilde`, `eta_D_tilde_dot`, the `xi` leaves and the blocks none; `z`, `r`, `Jp`, `JtJp_seed`, `w_tilde` both.
3. `frame` is written `(D, U, G, R)` on six tilde functions: it is `(D, U, L, R)`.
4. `w`: `min(F_in_i,F)+W+(Ni,)`; it returns the input as given, `F_in_i` (its docstring says so).
5. `nu_L_dot`: "(rLi,) or (rGi,)"; both forms are `rG` (`rL[i]`, and `rR[d]` at bond `d`).
6. `coordinates` and `centers` lack the `None` alternative.
7. `_subnetwork` and `_trunk` tie `tucker[i]` to `tt[i]`'s `n[i]`, false at the trunk's own site.
8. `_tensor` and `_objective`: "len=d, (ri,ni,r(i+1))", but one core may carry a stack.

**The choices put to him**: (a) allow the import of `Spec` in the guard, and apply the patch; (b) keep the reference in the comment form as
the one deliberate exception, and correct the eight false comments as comments (test mode reads comments too).
