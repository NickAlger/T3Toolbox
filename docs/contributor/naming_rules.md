# What a rename can change

For someone about to name something new or change an existing name. Search
[`../glossary.md`](../glossary.md) for the idea first: a thing that already has a word keeps it. The
grammar, the module map, the semantic markers and the deliberate exceptions are in
[`../naming_conventions.md`](../naming_conventions.md). This page says which parts of a name carry
meaning, so that a change keeps what the name claims. How to carry out a rename safely is in
[`refactoring_methodology.md`](refactoring_methodology.md).

| Part of a name | What it tells the reader | A change to it |
|---|---|---|
| A semantic marker: `corewise`, `numerically_` | Which of two near-twins with different mathematics this is: `sum_stack` is the tensor sum, `sum_stack_corewise` the sum of cores; `has_minimal_ranks` is integer arithmetic, `has_numerically_minimal_ranks` an SVD | changes what the function claims to compute |
| A converter's operand types: `from_t3`, `from_ut3`, `from_t3frame` | Which layer and which object goes in or comes out | to one unified name loses that |
| No `u` on a `tt_` chain function | It serves both layers; `utt_` is reserved and has no members | to a `utt_` twin splits one function in two; a new chain operation for both layers goes in `tt_operations` under the plain name |
| A cataloged exception or intended asymmetry | A choice that was weighed against the grammar | to fit the grammar undoes that choice; the catalog in `naming_conventions.md` is the record of them |
