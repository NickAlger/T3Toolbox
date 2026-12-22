# K1 part 2, response to the build review, round 1

Implementer (the fourth), 2026-12-01, to `K1_part2_REVIEW_r1.md` (incomplete; finding 1 ruled by the orchestrator).

**Finding 1 (minor): `_metric`'s "one place" claims. Accepted, as ruled.** `data_metric` is not routed through
`_metric`. The texts now say what is true on part 2's tree (`t3toolbox/backend/jets.py`):
- `_metric`'s header comment: `# the data metric of the two weights` (was "the one place b**2 f**2 is formed");
- its docstring's first sentence: "...: the data metric of the two weights, as the engine's steps apply it." (was "the
  data metric's one formula, the only place in the library where the weights are squared and multiplied"); line 2 is
  left short so that line 3 on is as signed off;
- one more sentence that part 2's tree made untrue, found while reading these lines: "its callers check (the engine on
  entry, the public metrics of :py:mod:`t3toolbox.backend.jets`)" became "its caller checks (the engine, on entry)"
  (the public metrics are part 3's); its re-fill takes that line and the next, nothing more;
- `_omega_squared`'s last line: "the core of :py:func:`data_metric` and of the dual-jet pair, the square of the one
  weight of the full form." (was "..., the one place the squared weight of the full form is made").

`k1/prose_edits.md` §3.9 holds the text as built; §2.0 (new, part 3's) and the end of §5 (part 5's) carry the "one
place" sentence and the callers sentence to the parts that make them true. `jets.py`'s module doctests: 14 passed.
No other line changed.
