# Which `contract` calls rely on a size of 1 broadcasting against another size

Measured 2026-12-14 at `74f6bc35` by running the whole suite once (`-n 4`; 2,414 passed, 6 skipped, 2 xfailed) with
`contract_broadcast_probe.py` (beside this file) loaded as a pytest plugin. It wraps `contractions.contract` at test
time and records each call in which one einsum letter gets the size 1 from one operand and a larger or zero size from
another. Nothing in the repository was changed. Plain `einsum` calls are not seen by it.

- `contract` calls: 7,756,085, from about 1522 distinct (call site, string) pairs in the busiest worker.
- Strings that ever broadcast: 37. Calls that did: 8,867.
- Two places only. `backend/base/contractions.py` lines 878, 928, 963 are `jet_contract` calling `contract` for the
  engine's steps: the leaf operand (`PWCi`, `WCi`, `PWo`) has sample axes of size 1 where the others have the open
  legs (see `dev/refactor/IDEA_open_leg_leaves_for_part2.md`). `backend/algebra/padded_frames.py` has a `k` axis of
  size 1 against one of size 0.

| broadcasting calls | all calls of that string there | site | string | example operand shapes |
|---|---|---|---|---|
| 320 | 5912 | `backend/algebra/padded_frames.py:508` | `Ckxb,Cka->Caxb` | `[[1, 1, 1], [0, 1]]` |
| 320 | 5912 | `backend/algebra/padded_frames.py:510` | `Ckxb,Ckz->Czxb` | `[[1, 1, 1], [0, 0]]` |
| 320 | 5912 | `backend/algebra/padded_frames.py:507` | `Caxk,Ckb->Caxb` | `[[1, 1, 1], [0, 1]]` |
| 320 | 5912 | `backend/algebra/padded_frames.py:509` | `Caxk,Ckz->Caxz` | `[[1, 1, 1], [0, 0]]` |
| 320 | 5912 | `backend/algebra/padded_frames.py:604` | `Ckxb,Cak->Caxb` | `[[1, 1, 1], [1, 0]]` |
| 320 | 5912 | `backend/algebra/padded_frames.py:603` | `Caxk,Cbk->Caxb` | `[[1, 1, 1], [1, 0]]` |
| 318 | 6471 | `backend/algebra/padded_frames.py:464` | `Cxnk,Ckb->Cxnb` | `[[3, 3, 1], [0, 1]]` |
| 318 | 6471 | `backend/algebra/padded_frames.py:466` | `Cxnk,Ckz->Cxnz` | `[[3, 3, 1], [0, 0]]` |
| 318 | 6471 | `backend/algebra/padded_frames.py:487` | `Cknx,Cka->Canx` | `[[1, 3, 3], [0, 1]]` |
| 318 | 6471 | `backend/algebra/padded_frames.py:489` | `Cknx,Ckz->Cznx` | `[[1, 3, 3], [0, 0]]` |
| 318 | 4387 | `backend/algebra/padded_frames.py:551` | `Cknx,Cak->Canx` | `[[1, 3, 3], [1, 0]]` |
| 318 | 4387 | `backend/algebra/padded_frames.py:579` | `Cxnk,Cbk->Cxnb` | `[[3, 3, 1], [1, 0]]` |
| 1426 | 81922 | `backend/base/contractions.py:878` | `PWCa,Caib,PWCi->PWCb` | `[[3, 2, 3, 2], [2, 3, 3], [3, 1, 1, 3]]` |
| 846 | 132733 | `backend/base/contractions.py:878` | `Caib,PWCi,PWKCb->PWKCa` | `[[2, 3, 3], [3, 1, 1, 3], [3, 2, 3, 3]]` |
| 357 | 53010 | `backend/base/contractions.py:878` | `PWKCa,Caib,PWCi->PWKCb` | `[[3, 2, 3, 2, 2], [2, 3, 3], [3, 1, 1, 3]]` |
| 288 | 63525 | `backend/base/contractions.py:878` | `PWCa,PWCi,PWKCb->KCaib` | `[[3, 2, 3, 2], [3, 1, 1, 2], [3, 2, 3, 2]]` |
| 276 | 136065 | `backend/base/contractions.py:928` | `Caib,WCi,PWKCb->PWKCa` | `[[2, 3, 3], [3, 1, 1, 3], [3, 3, 2, 3, 3]]` |
| 261 | 36727 | `backend/base/contractions.py:878` | `PWCa,KCaib,PWCi->PWKCb` | `[[3, 2, 3, 2], [2, 2, 3, 3], [3, 1, 1, 3]]` |
| 261 | 53010 | `backend/base/contractions.py:878` | `PWCa,Caib,PWKCi->PWKCb` | `[[3, 2, 3, 2], [2, 3, 3], [3, 1, 1, 2, 3]]` |
| 216 | 50452 | `backend/base/contractions.py:878` | `PWKCi,PWo->KCio` | `[[3, 2, 3, 3], [3, 1, 1, 4]]` |
| 134 | 18184 | `backend/base/contractions.py:878` | `KCaib,PWCi,PWCb->PWKCa` | `[[2, 2, 3, 3], [3, 1, 1, 3], [3, 2, 3, 3]]` |
| 134 | 34493 | `backend/base/contractions.py:878` | `Caib,PWKCi,PWCb->PWKCa` | `[[2, 3, 3], [3, 1, 1, 2, 3], [3, 2, 3, 3]]` |
| 130 | 20753 | `backend/base/contractions.py:878` | `PWKCa,PWCi,PWCb->KCaib` | `[[3, 2, 3, 2], [3, 1, 1, 2], [3, 2, 3, 2]]` |
| 90 | 97253 | `backend/base/contractions.py:928` | `PWCa,Caib,WCi->PWCb` | `[[3, 3, 2, 3, 2], [2, 2, 3], [3, 1, 1, 2]]` |
| 84 | 120899 | `backend/base/contractions.py:928` | `PWKCa,Caib,WCi->PWKCb` | `[[3, 3, 2, 3, 2], [2, 2, 3], [3, 1, 1, 2]]` |
| 84 | 61378 | `backend/base/contractions.py:963` | `PWCa,WCi,PWKCb->KCaib` | `[[3, 3, 2, 3, 2], [3, 1, 1, 2], [3, 3, 2, 3, 2]]` |
| 72 | 32679 | `backend/base/contractions.py:928` | `KCaib,WCi,PWCb->PWKCa` | `[[3, 3, 3], [3, 1, 1, 3], [3, 3, 2, 3, 3]]` |
| 72 | 32663 | `backend/base/contractions.py:928` | `Caib,WKCi,PWCb->PWKCa` | `[[3, 2, 3], [3, 1, 1, 2], [3, 3, 2, 3, 3]]` |
| 60 | 30922 | `backend/base/contractions.py:963` | `PWKCa,WCi,PWCb->KCaib` | `[[3, 3, 2, 3, 2], [3, 1, 1, 2], [3, 3, 2, 3, 2]]` |
| 60 | 88121 | `backend/base/contractions.py:928` | `PWCa,KCaib,WCi->PWKCb` | `[[3, 3, 2, 3, 2], [2, 2, 2], [3, 1, 1, 2]]` |
| 60 | 117913 | `backend/base/contractions.py:928` | `PWCa,Caib,WKCi->PWKCb` | `[[3, 3, 2, 3, 2], [2, 3, 2], [3, 1, 1, 3]]` |
| 42 | 20753 | `backend/base/contractions.py:878` | `PWCa,PWKCi,PWCb->KCaib` | `[[3, 2, 3, 2], [3, 1, 1, 2], [3, 2, 3, 3]]` |
| 36 | 38834 | `backend/base/contractions.py:963` | `PWKCi,PWo->KCio` | `[[2, 3, 2, 3, 3], [2, 3, 1, 1, 4]]` |
| 36 | 14190 | `backend/base/contractions.py:963` | `PWCa,WKCi,PWCb->KCaib` | `[[3, 3, 2, 3, 2], [3, 1, 1, 2], [3, 3, 2, 3, 3]]` |
| 6 | 4526 | `backend/base/contractions.py:878` | `PWKCi,PWo->WKCio` | `[[3, 2, 3, 2, 3], [3, 1, 1, 5]]` |
| 6 | 6782 | `backend/base/contractions.py:878` | `PWCa,PWCi,PWKCb->WKCaib` | `[[3, 2, 3, 2, 2], [3, 1, 1, 2, 3], [3, 2, 3, 2, 4]]` |
| 2 | 2282 | `backend/base/contractions.py:878` | `PWKCa,PWCi,PWCb->WKCaib` | `[[3, 2, 3, 2, 2], [3, 1, 1, 2, 3], [3, 2, 3, 2, 4]]` |
