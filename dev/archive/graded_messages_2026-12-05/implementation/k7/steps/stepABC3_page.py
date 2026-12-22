"""K7 part ABC, step 3: ``docs/contributor/testing_strategy.md`` (K7_DESIGN_NOTE.md §2 C; prose §2, in full).

The texts are prose §2.1 to §2.3, copied verbatim into ``new_tests/page_2_{1,2,3}.md.txt``, but for one dash: the
sentence §2.1 carries over from the page ("Garbage includes derived containers ...") keeps the page's ``—`` (the
orchestrator, 2026-12-05: a carried sentence is not changed incidentally); the new text takes the prose's ``--``:
- §2.1: the precision "Garbage means FINITE garbage" becomes "What garbage may be depends on who holds the masks";
- §2.2: the new section "Junk in the padding: where it is checked, and the rule for new code", after "### 2.
  Garbage-padded inputs" and before "## The stack matrix";
- §2.3: the checklist's item 3.

    python3 -B stepABC3_page.py TREE
"""
import pathlib
import sys

from _edit import Files, sub

HERE = pathlib.Path(__file__).parent / 'new_tests'
F = Files(sys.argv[1])
P = 'docs/contributor/testing_strategy.md'
t = F[P]
t = sub(t, '''- **"Garbage" means FINITE garbage.** The masks act by multiplication, so a NaN or inf in a padded slot
  survives as `0·NaN = NaN` (library-wide, pre-existing); the contract is "finite garbage is don't-care".
  Garbage includes **derived containers**, not only the op's direct inputs — the exact Hessian's tests also
  corrupt a hand-built shared companion's padded levels and every edge of the direction `θ̂`, including the
  corewise boundary-bond slots.
''', (HERE / 'page_2_1.md.txt').read_text(), '§2.1')
t = sub(t, '''
## The stack matrix
''', '\n' + (HERE / 'page_2_2.md.txt').read_text() + '''
## The stack matrix
''', '§2.2')
t = sub(t, '''3. **garbage-padded-input** robustness (clean == dirty);
''', (HERE / 'page_2_3.md.txt').read_text(), '§2.3')
F[P] = t
F.write()
