# Archived 2026-12-20: the dry port of T3Polynomial (P18, 2026-12-08)

A port of the consumer T3Polynomial to the branch's interface, run on 2026-12-08, before the redesign of frames and
tangents and before the padded start was rebuilt: `dry_port.py` uses `padded_from`, `'cone'` and `start_frame`, which are
gone, so it does not run. `NOTES.md` records what the port needed and what the interface looked like from the consumer's
side; those observations are copied into `dev/units/fitting_layers/carried_over.md`, whose unit re-runs the port at its end.
