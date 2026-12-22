"""What the library's functions ask of their arguments beyond shapes, as their signatures state it: the properties, which the
mathematics needs, and the limitations, which the implementation does. The list is ``what_functions_ask.json``. A new line in it is
a function asking for more than it did: it needs an argument that the function is wrong without it, and a limitation the
maintainer's agreement (``CLAUDE.md``, "Don't add preconditions or limitations where they are not needed"). To write the list
again: ``PYTHONPATH=$PWD python tests/test_what_functions_ask.py``."""
import importlib
import inspect
import json
import os
import pkgutil
import unittest

import t3toolbox
from t3toolbox.backend.base.type_patterns import signature_statements

LIST = os.path.join(os.path.dirname(__file__), 'what_functions_ask.json')


def asked() -> dict:
    """{'properties': {function: {argument: [word, ...]}}, 'limitations': the same}, read from the signatures."""
    out = {'properties': {}, 'limitations': {}}
    for info in pkgutil.walk_packages(t3toolbox.__path__, 't3toolbox.'):
        module = importlib.import_module(info.name)
        found = [f for f in vars(module).values() if inspect.isfunction(f)]
        found += [getattr(f, '__func__', getattr(f, 'fget', f)) for cls in vars(module).values() if inspect.isclass(cls)
                  for f in vars(cls).values()]
        for f in found:
            f = inspect.unwrap(f) if inspect.isfunction(f) else f
            if not inspect.isfunction(f) or f.__module__ != info.name:
                continue
            for argument, stated in signature_statements(f).items():
                for kind in out if not argument.startswith('return') else ():
                    words = [p.word + ('' if p.condition is None else ' if %s%s' % ('not ' * p.negated, p.condition))
                             for _, statement in stated for p in getattr(statement, kind)]
                    if words:
                        name = '%s:%s' % (info.name[len('t3toolbox.'):], f.__qualname__)
                        out[kind].setdefault(name, {})[argument] = list(dict.fromkeys(words))
    return {kind: dict(sorted(functions.items())) for kind, functions in out.items()}


class TestWhatFunctionsAsk(unittest.TestCase):
    maxDiff = None

    def test_the_list_is_what_the_signatures_say(self):
        with open(LIST) as f:
            listed = json.load(f)
        now = asked()
        for kind in now:
            with self.subTest(kind=kind):
                self.assertEqual(now[kind], listed[kind], 'What functions ask for has changed. If that is meant, see the top of this '
                                                          'file, then write the list again.')
        self.assertTrue(now['properties'] and now['limitations'])


if __name__ == '__main__':
    with open(LIST, 'w') as out:
        json.dump(asked(), out, indent=1)
        out.write('\n')
