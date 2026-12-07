"""pytest plugin for an experiment: leave out the tests listed in slow_tests_10s.txt."""
import os
_HERE = os.path.dirname(os.path.abspath(__file__))

def pytest_collection_modifyitems(config, items):
    with open(os.path.join(_HERE, 'slow_tests_10s.txt')) as f:
        slow = {line.strip() for line in f if line.strip()}
    keep = [it for it in items if it.nodeid not in slow]
    config.hook.pytest_deselected(items=[it for it in items if it.nodeid in slow])
    items[:] = keep
