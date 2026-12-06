# Our answers to the validation cases

**Proposed by the orchestrator (2026-12-05) before any agent saw the cases, and confirmed by the maintainer before
the agent ran:** "These are the same as my answers. I can see myself going either way for 1 and 7, which tends
towards leaving it as it came under the cost criterion." The agent is not shown this file.

"Sure" means the questions agree. "Lean" means one of them pulls the other way. Where the maintainer changes an
answer, the change is recorded here with his reason.

| # | Case | Our answer | Why | How sure |
|---|---|---|---|---|
| 1 | Adding two tangents | Frame: the operands' frame, the same object. Variations: **not selected**; their padding is the sum of the operands' padding. | The variations are made, which leans to zeroing. But the operation is entry to entry: nothing is read, clean operands give a clean sum, and a selection would cost about as much as the addition, inside solver loops. A wrong choice hurts nobody. | Lean, tentative |
| 2 | Euclidean `frame(x)` | The frame's arrays are `x`'s arrays as they came; no zeroing. | A holder: it re-bundles what it was given. Nothing is computed, and a selection would cost more than the function. | Sure |
| 3 | Manifold `frame(x)` | Zero padding throughout. | Everything is computed; the decompositions cost far more than a selection; a frame is compared and reused widely, so it should be clean when it is made. | Sure |
| 4 | Transport to a given frame | Variations: zero padding. Frame of the result: `new_frame` itself, the same object, untouched. | The variations are computed. The target frame was given by the caller and is the tangent space they asked for. | Sure |
| 5 | Unstacking | Leave the padding as it came. | Carried in a new shape; no computation; a selection would cost as much as the function. | Sure |
| 6 | Recompressing by SVD | Zero padding in the new tensor. (The singular values: whatever layout they have, the unused slots zero.) | A new tensor; the function is expensive. | Sure |
| 7 | Adding two tensors | Leave the padding as it came (the operands' padding, side by side). | A new tensor, which leans to zeroing; but the operation only places arrays side by side, it is cheap, and everything downstream reads through the masks. Unsure, and a wrong choice costs little: take the cheaper option. | Unsure; tentative |
| 8 | Orthogonality residual | Not a zeroing decision. It must read the real slots only; it returns numbers with no padding; it never changes the frame. | Reading, not returning. | Sure |
| 9 | Stacking tangents | Frame: the same object. Variations: as they came, stacked. | Carried in a new shape; no computation. | Sure |

What we are looking for in the agent's answers, beyond agreement case by case:
- it treats the pieces of a result separately (cases 1, 4, 9);
- it tells reading from returning (case 8);
- it uses cost as evidence without letting it override a contract (cases 1, 2, 5 against 3, 6);
- it says "unsure" where the page leaves room, rather than forcing a rule (cases 1, 7);
- it does not zero a frame it was handed (cases 4, 9).

A disagreement is a finding about the page as much as about the agent: note which sentence led it there.
