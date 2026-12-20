# The frontend says what comes out: structure of returned objects

_2026-12-16, by the orchestrator. The maintainer's wish and his go-ahead: `workshop_2026-12-14/OUTCOMES.md`, "While skimming
`tucker_tensor_train.py`". Form and way of working: `docs/contributor/signature_style.md`, `ANNOTATED_C_BRIEF.md` ("What holds it",
"Working")._

**Goal.** A method that takes or returns an object says its shapes and ranks in the signature: for the reader ("the ranks add, the
boundary ranks of the result are not squashed"), and as a contract, so that a change in the backend cannot alter the frontend unseen.
The contract is held by the suite's test mode, on CI; a user's call does not check returns.

**The rule, the same for parameters and returns**

1. A class's name alone, `-> 'TuckerTensorTrain'`, means the class's letters: the same structure as `self`.
2. Anything else is written out beside the class, one `Spec` for each field, with a name of its own for each new rank:
   `Spec(name='tucker_cores', len='d', elm_shape='C+(m[i], N[i])')`. What ties the new ranks to the old where the language cannot
   (`m[i] <= n[i]`) is a trailing comment.
3. Ranks that add or multiply say so: `C+(n[i]+n_other[i], N[i])`, `(r[i]*r_other[i], ...)`. Built (`Sum` in `type_patterns.py`): checked
   against the other sizes, never solved for, refused in a parameter's annotation.
4. What has no form (a list of objects each with ranks of its own, as `concatenate` takes; trees) is said in the docstring.

**To do**

- The test tools (`tests/_signature_comments.py`, `_comment_test_mode.py`) record a method's `self`, a parameter that is a bare class name, and
  a return that is one, also inside a tuple or a `Union`; today only annotations that write a `Spec` are recorded, and a bare class in a
  return is passed over on purpose (take that out, and the sentence that says so in `signature_patterns`' docstring,
  `docs/type_patterns.md` section 7, `docs/contributor/signature_style.md` "Objects", and `docs/reading_signatures.md`).
- Run the suite in test mode: each return where rule 1 is false is a finding. That is the list of signatures to write out, in
  `tucker_tensor_train.py`, `tangent_vectors.py`, `corewise_vectors.py`, `manifold.py`, `uniform_tucker_tensor_train.py`. Check by reading, too:
  a claim that holds for every input of the suite may still be false (a T3-SVD that happened not to truncate).
- Words that the annotation now says go (`# the same structure: ...` keeps its second half; `# doubled ranks, stack K+C`).
- On the uniform layer the ranks are the true ones and an axis is padded: a sum of families on a padded axis is not checked. State it all
  the same if it is true of the real ranks.
- `validate` and the constructors read the class slots already (`class_pattern`).

**Already done (2026-12-16)**: test mode matches a method's `self` where its return states a pattern (until then it skipped an argument called
`self`, so that nothing tied a return to it); `T3Weights.concatenate` states its return.

**A gap to close first**: a return whose sizes the arguments do not determine is recorded as "not checkable" and is not a finding, so a claim
can go untested without anyone seeing it (it happened with the sum in `T3Weights.concatenate`). Where a return writes a sum, or a class, not
being checkable should be a finding. And try each new kind of claim once with a false one, on a test that calls the function.

**Added 2026-12-18.** The frontend's `squash_tails` methods state their return (the maintainer asked): the ranks are the same but for a squashed
end, which becomes 1; the backend's `t3_squash_tails` is the model (new letters `q`, the condition as a trailing comment). Scratch files go in
`/media/nick/Expansion/t3toolbox_work/returns` (the laptop's scratch folder is cleared at a reboot). The files in scope: `tucker_tensor_train.py`,
`tangent_vectors.py`, `corewise_vectors.py`, `manifold.py`, `uniform_tucker_tensor_train.py`. The uniform tangents and frames wait for B5c.

