# U32. Where the test suite's time goes

Noted 2026-12-30, not started. An assessment of the whole suite's run time, put off until the uniform layer's tests are in order (U25), so that what is learnt there can serve as the model.

## Why

The suite was measured once, on 2026-12-07 (`dev/archive/process_2026-12-08/speed/report.html`): 2,080 tests, 37 minutes, brought to 14 by four workers, releasing jax's memory, and keeping compiled programs on disk. It has about 5,150 tests now. CI takes about an hour for a
push, and a local run in CI's signature mode took 49 minutes on four workers (2026-12-30). The new tests of the uniform layer, 1,465 of them in `tests/uniform/`, take a few minutes. So the hour is somewhere else, and nobody has looked.

## What is known, and how far to trust it

No clean timing of the suite in ordinary mode has been made since 2026-12-07. The numbers below come from the durations that the test selector (`pytest-testmon`, `.testmondata`) recorded for each test when it last ran, up to 2026-12-29. They were recorded with coverage tracing
on, which slows plain Python more than it slows compiling, so only the shares mean anything, and those roughly.

| | |
|---|---|
| The slowest 20 tests | a quarter of the time |
| The slowest 90 | half |
| The 4,014 tests under one second | 11% |

| Theme | Share | Tests |
|---|---|---|
| Fits and optimizers, outside the jit table | 18% | 357 |
| Sampling: the dense definitions, settings, the engine | 15% | 571 |
| The plan, samples in sequence and on devices | 15% | 74 |
| The table of functions under jax and `jit`, `tests/test_dispatch.py` | 14% | 153 |
| Oracle sweeps, `tests/test_oracle_sweep.py` | 10% | 7 |
| Curvature and augmented frames | 6% | 230 |
| `tests/uniform/` | 5% | 1,465 |

| Added | Files | Share |
|---|---|---|
| Before 2026-12-08 | 70 | 64% |
| 2026-12-22 to 2026-12-27, the performance work (`test_plan.py`, `test_samples_in_sequence.py`, `test_samples_on_devices.py`, `test_measured_plan.py`) | 32 | 20% |
| Since 2026-12-27 | 100 | 11% |

On 2026-12-07 the jit table alone was half of the suite's time; it is about a seventh now. Inside it, 12 of its 153 tests take a third of its time: whole fits, alignment loops and augmented starts run compiled.

## What is not known

Why CI takes an hour. Three things differ between the 14 minutes of 2026-12-07 and CI today, and their shares have not been separated: the disk cache of compiled programs is off in CI, so everything is compiled; CI runs in the mode that checks every call against its
signature (`T3TOOLBOX_TYPE_TEST_MODE`); and the suite has grown.

## A lead: numpy's threads (2026-12-30)

The checker of the local model's tests measured, on a busy machine, that about half of those two files' time was numpy's threads waiting for each other: one singular value decomposition of a 144 x 60 matrix took 97 ms as the suite runs it and 1.8 ms with numpy held to one
thread, and the two files took about 28 s as they are and about 15 s on one thread. Neither `tests/conftest.py` nor `tools/run_gate.sh` sets the number of threads, and the suite runs on four workers, each of which lets numpy start its own. Not measured on a quiet
machine, and not for the whole suite: the first thing to measure when the unit is taken up, since it may account for a large part of the time and costs one line to change.

**A second measurement, on a quiet machine (2026-12-31).** The 173 fit tests of `tests/uniform/` in one process: 60 s as run with 128 s of processor time, and 56 s with numpy on one thread with 56 s of processor time. So in one process the threads cost little wall time and
double the processor time; on four workers that processor time competes. The writer of one of the families found numpy's SVD no slower on one thread once the machine was quiet, and withdrew the earlier remark for a single process. Still not measured: the suite on four workers
with and without the threads held.

## A first step, when the unit is taken up

Three timed runs of the whole suite on a quiet machine, with the time of every test (`--durations=0`): ordinary mode with the cache warm; ordinary mode with the cache off; signature mode. The differences say what compiling costs and what the signature mode costs. Then the
slowest tests by name, about ninety, each with what it is and whether it runs something that is meant to be compiled.

## What the maintainer has said about it (2026-12-30)

To be weighed when the unit is planned; said in a discussion of the jax and `jit` tests, not as rulings for this unit.

- Be judicious: no new framework before the present one is understood. The earlier work is the report named above and the comments in `tests/conftest.py`.
- The jax compiler is trusted and is not what the tests test. Numbers that are right in numpy are right in jax.
- Tracing through `jit` is the guard that a function dispatches to jax and can be compiled. A scan of the source for stray `np.` adds little beside it.
- A compiled run is for what is meant to be compiled for performance: what has `compiled=` or `use_jit=`, such as the CG loop of Newton-CG and the alignment loop. Fits that run compiled are chosen to be cheap.
- A lower optimization level of the compiler was tried on 2026-12-07 and saved little (six compiles: 9.7 s to 7.1 s, with single-precision numbers moving in the fifth digit).

For the uniform layer this is being done now, within U25: a table of tracing tests for `t3toolbox.uniform`, and a short list of compiled runs. What comes out of it is the model to look at first.
