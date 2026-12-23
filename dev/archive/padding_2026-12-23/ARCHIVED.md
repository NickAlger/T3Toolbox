# Archived 2026-12-23: U7, what padding may hold

This folder is history: the unit's page, moved here from `dev/units/padding/`. Nothing here is kept up to date.

**The ruling (the maintainer, 2026-12-23):** "We promise nothing about the padding. If there is nan in the padding then a tensor may fail to be equal to itself and this is fine. It is the
user's responsibility to make sure the padding is finite." For users: `docs/uniform_equivalence_contract.md`, "The fill must be finite".

| Items | Outcome |
|---|---|
| 1, 6 (right answers with `nan` or `inf` in the padding) | parked, with the measurement: `dev/parked/README.md` |
| 2 (`out_mask`, code that only cleans an output's padding) | U17, item 5, the uniform T3-SVD written once. Each use is to be checked: some SVD steps rely on the clean padding of the step before |
| 3 (tests of bitwise equality) | left as they are; loosen one when it gets in the way |
| 4 (leftovers of the packing arc) | dropped: withdrawn on 2026-12-06 |
| 5 (the Newton display read padding) | fixed, with a second fault in the same line: on the manifold the step was compared with the norm of the stored cores, not of the tensor |
