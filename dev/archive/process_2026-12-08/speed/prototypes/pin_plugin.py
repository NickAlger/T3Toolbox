"""pytest plugin for an experiment: pin each xdist worker to one core of its own."""
import os

def pytest_configure(config):
    worker = os.environ.get('PYTEST_XDIST_WORKER')            # 'gw0', 'gw1', ...
    if worker and hasattr(os, 'sched_setaffinity'):
        cores = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {cores[int(worker[2:]) % len(cores)]})
