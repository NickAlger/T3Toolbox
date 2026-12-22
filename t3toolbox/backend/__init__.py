"""The backend: functions on raw core tuples and supercores.

It is in five folders, each importing only from those before it: ``base``, ``algebra``, ``sampling``,
``optimization``, ``reference``. Nothing is re-exported here: import the module you need, e.g.
``from t3toolbox.backend.sampling import probing``. Each module carries its own ``__all__``, and module
names follow the prefix grammar in ``docs/naming_conventions.md``.
"""
