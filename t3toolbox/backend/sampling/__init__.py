# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Sampling a tensor without forming it (entries, apply, probe), with jets, tangent forms and transposes,
and the handling of sample data. The public functions (``probing``, ``apply``, ``entries``,
``ut3_sampling``, ``utv_sampling``) are thin: each makes one call to the engine (``sampling_variables``,
built from ``sampling_steps``). Imports from ``base`` and ``algebra``.
"""
