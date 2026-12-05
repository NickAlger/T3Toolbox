"""K7 part D, step 12 (texts only; the review's minor, after part D's sign-off): ``t3toolbox/fitting.py``'s two
docstrings that called the frontend local model's same-frame guard numerical and skipped under ``unsafe()`` or a
trace: the module docstring and ``LocalModel``'s class docstring. Since part D, other core shapes, mode sizes or rank
masks are refused always (structural: safe mode, ``unsafe()`` and under ``jit``); only other values on the real
slots are the numerical check, made in safe mode and skipped under ``unsafe()`` or a trace. Both places say so in one
wording; only the changed sentences are re-wrapped.

    python3 -B stepD12_guard_texts.py TREE       (after D1 to D11)
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 't3toolbox/fitting.py'
t = F[P]
t = sub(t, """(e.g. ``geometry.randn(model.frame)``); a step at a different frame raises the numerical same-frame guard
(skipped under ``safety.unsafe()`` / a jax trace), like :py:class:`~t3toolbox.manifold.T3Tangent`.
""", """(e.g. ``geometry.randn(model.frame)``); a step at a different frame is refused by the same-frame guard, like
:py:class:`~t3toolbox.manifold.T3Tangent`'s: other core shapes, mode sizes or rank masks always (a structural check,
in safe mode, under ``safety.unsafe()`` and under a jax trace), other values on the real slots by a numerical check
(made in safe mode, skipped under ``safety.unsafe()`` and a jax trace).
""", 'the module docstring')
t = sub(t, """    must be a tangent at :py:attr:`frame` (the same-frame guard, numerical, skipped under ``safety.unsafe()`` and a
    jax trace).
""", """    must be a tangent at :py:attr:`frame`. The same-frame guard refuses other core shapes, mode sizes or rank masks
    always (a structural check, in safe mode, under ``safety.unsafe()`` and under a jax trace), other values on the
    real slots by a numerical check (made in safe mode, skipped under ``safety.unsafe()`` and a jax trace).
""", 'the class docstring')
F[P] = t
F.write()
