# Brief: write one docstring under draft guidelines (a trial of the guidelines)

The maintainer of T3Toolbox (`/home/nick/repos/T3Toolbox`, a library for Tucker tensor trains) is trying out new
guidelines for API documentation. You write the docstring of ONE existing function under them. The purpose is to see
what the guidelines produce and where they are unclear, so follow them as written and use your own judgement where
they leave room. Nobody has told you what the result should look like.

Read, in this order:
1. `/tmp/claude-1000/s/525195514197/scratchpad/doctrial/GUIDELINES.md`: the guidelines. They govern.
2. `/home/nick/repos/T3Toolbox/docs/contributor/signature_style.md` and `docs/contributor/doctest_style.md`: how
   signatures carry types here, and how examples are written and run.
3. The function named in your lane, its body, and whatever else in the library you need in order to say truthfully
   what it computes (the functions it calls, `docs/glossary.md`, a docs page on the topic). Describe the library as it
   is today.

Produce, in the file named in your lane (markdown):
1. **The docstring**, in a fenced block, exactly as it would appear in the source (with its indentation). Leave the
   signature as it is; if you think a signature comment is missing or wrong, say so in section 3 instead.
2. **Verification.** Every example in your docstring must have been run by you with doctest, and its output must be
   what was printed. Say how you ran it. (One way: put the docstring's text in a scratch `.txt` file and run
   `PYTHONPATH=/home/nick/repos/T3Toolbox /home/nick/miniconda3/envs/t3toolbox/bin/python -m doctest <file>`; no
   output means it passed.) Any identity or precondition you state must be something you checked, by running it or
   by reading the code; say which.
3. **Notes on the guidelines** (this is as valuable as the docstring): where a guideline was unclear, where two
   pulled against each other and how you resolved it, what you wanted to say and left out and where that content
   would belong, anything about the function you could not determine, and anything in the existing docstring you
   believe is wrong.
4. One line: the line count of the existing docstring and of yours.

Rules: do not modify anything under `/home/nick/repos/T3Toolbox`; no git operations. Write only inside
`/tmp/claude-1000/s/525195514197/scratchpad/doctrial/`. Do not run the test suite. Your final message to me: at
most 150 words.
