# Tests: what we are aiming for

For someone writing or changing a test of a library function. Frontend and backend functions are both public, and each has tests of its own.

A test has two readers. One has just changed the library and sees the test fail: they want to know what broke, and whether the fault is in their change or in the test. The other wants to know what the function is meant to compute: a good test is the most exact statement of that which also runs. Neither wrote the test.

## Aims, most important first

A good test is:

- **A. True to the mathematics.** It holds because of what the function computes, and would hold of any correct implementation. It asserts nothing that is merely so today.
- **B. Simple.** It reads as the mathematics it checks.
- **C. Strong enough.** A plausible wrong implementation fails it.
- **D. Fast enough.** Its cost is in proportion to what it claims, so that it is run often.
- **E. Written with judgement.** No procedure produces a good test, and this page is not one. It gives ideas to reason with.

**Strength and speed have a point of enough; simplicity does not.** Once a wrong function fails and a test costs no more than its claim is worth, more strength and more speed buy little, and they are paid for in simplicity. So when the aims pull apart, look at what is being bought and what it costs in all. A little time saved in one test is not worth a helper the reader has to learn; the same time saved in something every test calls adds up, and may be. A test of a whole fit can take far longer than the test of a definition and be worth it. One more case that can catch nothing the others cannot is not worth its lines; a case that catches a mistake nothing else catches is worth a great deal.

## What to test

Work out what the function computes, as mathematics, before writing anything. What there is to go on, the most trusted first:

1. **The mathematics.** Reasoning from first principles about what the function is for is the only source of truth. Everything written down can be wrong, whoever wrote it. Take a moment over it: the definition, and whatever else must be true of a correct result, which no specification lists. Identities: a transpose is the adjoint of its forward map; a projection is idempotent, and what it removes is orthogonal to the space; a linear map is linear; an orthogonalization keeps the tensor. Bounds: the error of a truncation, the order of a retraction, the rate of a method.
2. **The signature.** The Python types and the `Spec`s beside them: shapes, real slots, stacks, the properties an argument must have and a return has ([`signature_style.md`](signature_style.md)). It is the stated contract, and the most reliable thing written about the function. It can still be wrong.
3. **The code.** Read the function and what it calls. It says what is done, including what no signature can state.
4. **Docstrings and comments.** Helpful, and sometimes stale.

**The mathematics is the function in its generality.** A chain whose boundary legs have any size, cores that are not orthogonal, ranks that are not minimal, a stack: these are ordinary. The common case of a textbook is narrower than the function. The signature is the check on this: a restriction that your reasoning needs and the signature does not state is more likely your assumption than the function's.

**Where two sources disagree, one of them is wrong.** That is a finding. Raise it, and do not settle it quietly in the test. This holds for the signature too: if one looks wrong, correct it or raise it, since a test written to agree with a wrong signature locks the error in. And it holds for guidance, this page included, and for what the maintainer has said.

A test written from the code alone checks that the code does what the code does. The expected value comes from the mathematics, by a route that shares nothing with the function.

Claims worth looking for:

| Claim | A typical check |
|---|---|
| The definition | the dense tensor from the reference module, and a line of numpy |
| Every argument matters | for each parameter, a value that changes the answer, and a check that it did. Most mistakes that tests have missed were a function ignoring an argument |
| Identities | an adjoint pair, idempotence, linearity, a round trip, something that must not change |
| Bounds | an error within a proved bound, beside the ranks that give it meaning; the order of a rate |
| The representation, where it is the point | orthonormal cores, exact masks and ranks, widths kept, dtype kept |
| What is refused | a structural misfit raises in every mode; a broken numerical precondition raises in safe mode, and in unsafe mode the function computes. The input is wrong in one respect only, so that no other check can refuse it first; over a stack, one element is spoiled and the others are good |
| A limitation | tested as what it is, and called a limitation in the test |

### When the answer is not unique

A truncation, a retraction, a frame, a random draw and a fit each have many right answers. Comparing with one of them (a reference implementation, the other layer, an earlier run) rejects the others, and fails the day the algorithm is improved. What defines such a function is what every acceptable answer has, and often that is a bound:

| Function | What every acceptable result has |
|---|---|
| a truncated T3-SVD | ranks within the caps; an error no more than the root of the sum of the squared tails of singular values that the caps force (Oseledets). With one edge capped the answer is unique: the truncated SVD at that edge |
| a retraction | `retract(p, v) - (p + v)` is `O(‖v‖²)`, and its part in the tangent space is `O(‖v‖³)` ([`retraction_order.md`](../retraction_order.md)) |
| a Gaussian draw | its moments, with room for the sampling error |
| a fit | convergence, as its method should converge |

- **An error bound needs the ranks beside it.** The input returned unchanged meets every upper bound on an error. That the ranks are within the caps is what catches it. A lower bound then adds nothing: by Eckart-Young it holds of every tensor of those ranks.
- **A bound in a test is a theorem.** Say where it is proved: a docs page or a paper. Where there is none, give the argument in a few lines of the docstring, try the bound on many random inputs before relying on it, and list it in your report. A result that stands only in a test has been checked by nobody else. A constant found by running the function is the code describing itself.
- **A rate holds in its regime.** Choose sizes small enough for it and well above rounding, and assert the order with room.
- **A bound on a function high up checks everything below it at once.** It says that something below is wrong, and not what. The functions below keep tests of their own.

## Inputs that can fail

A test fails only on a mistake that its inputs can show. The generators of the reference module, `tests/_uniform_reference.py`, make the ordinary input: mode sizes that differ, ranks that differ, real slots with gaps, junk in all the padding, a stack whose elements differ in rank, boundary legs wider than one and different from each other, ranks that are not minimal, cores with no special property. Add what the function at hand could get wrong: one mode, rank zero, two operands of different widths, single precision, each of its options. Check that an input does what it is there for: a test of truncation whose tensor already has the lower ranks tests nothing. Where an input is drawn at random, assert in the test what it is there for, and run the file at a few other seeds before handing it in: a test does not pass by the luck of its draw.

**Each form of an argument, and each place where two options meet.** An argument that comes in several forms (one number, one for each edge, one for each stack element) is tried in each, with values that tell apart what could be confused: two caps that differ, a stack with two axes, a group of three modes. Where two options act together, test them together once.

Inputs do not come from the library's constructors. Those make only what the library makes: prefix masks, zero padding, orthonormal frames, legs of size one. A property that every object the library builds happens to have is not one a function may rely on. A frame is orthonormal in a test when the function's signature asks for that; and then another test gives it one that is not, and expects the refusal.

When a function fails on an ordinary input, it has a bug, or a precondition or a limitation that nobody wrote down. Report it, with the few lines that show it. Narrowing the input until the test passes hides it. So does adding a precondition to the function.

## What a test does not assert

Each of these has gone wrong here before.

- **Bits.** A floating point number is a small ball around a value. Numbers are compared to a tolerance, with `assert_close`, and never for equality, even where today's arithmetic gives equal bits: that differs between machines, libraries and versions. How many digits an operation keeps depends on the precision and on its conditioning; where the default tolerance does not fit, use another and say why beside it. What is exact is compared exactly: shapes, masks, ranks, dtypes, which error is raised.
- **Padding.** A test puts finite junk in the padding of what it passes, and looks at nothing in the padding of what comes back. Results are read through the masks that come back with them.
- **A gauge, unless it is the point.** Ask what matters here: the tensor, or its representation? Usually the tensor: compare dense tensors, norms, inner products, projectors, spans. Two correct frames can differ by the sign of any basis vector. Sometimes the representation is what the function is for (the cores are orthonormal after an orthogonalization; the masks after a direct sum): then test that, and as much of it as the function means to give.
- **The other layer.** The uniform layer is defined on its own, and not as the twin of the ragged layer. Expected values come from dense tensors. Ragged objects appear in the tests of the functions that convert.
- **An optimization path.** Two runs from one start can drift apart by O(1) and meet again at the solution, or end in different basins. That is the landscape and its conditioning, more so with every iteration. A test of a fit asserts that the method converges as that method should, with room in its bounds. It does not assert a step count, an iterate, or that two routes (jit and eager, two paddings) agree step by step.
- **The wording of an error.** A refusal is tested by its type and by what it names (the function, the argument), not by its sentence.

## Simple

Ideas, not a checklist.

- **One claim, in one line.** If you cannot say what a test claims in a line of mathematics, it is doing more than one thing. That line is its docstring.
- **A red test names the function.** One class for each function, named for it, in files laid out like the package. Several functions checked in one test fail together and do not say which.
- **The expected value never passes through the library**, least of all through the function's neighbours. The reference module says what objects mean and builds inputs; an operation is tested by its definition, a property or a bound, and not by a second implementation of it.
- **Flat.** Statements read from top to bottom: build the input, call the function, compute the expected value, compare. A loop over a few named cases is fine. A helper the reader has to study is a cost, and one longer than the tests it serves is probably a mistake. A few plain lines written twice are better than an abstraction.
- **Few imports.** numpy, the module under test, the reference module. A frontend test does not reach into the backend, and a backend test does not go through the frontend.
- **Small.** The smallest sizes at which the sizes still differ. Cases are chosen, each for a mistake it can show, and are not the product of every option with every other.
- **A law that many functions share is a table.** "Runs under jit", "refuses missing masks": one test, one row for each function. A definition is not a table.
- **Nothing that is not needed.** A test whose removal would let no mistake through can go.

## Frontend and backend

Each is tested against the mathematics, and not against the other. The dense definition is usually the same; the contract differs. A backend function computes on the raw arrays it is given, takes masks only where its own computation needs them, and runs no numerical check. A frontend function means the object that arrays and masks define together: the masks are required, `None` says that every slot is real, and preconditions are checked. A test that a frontend function equals its backend call shows only that a wrapper wraps.

## numpy and jax

Numbers are tested in numpy. That a function runs under jax and `jit` is one row of a table kept elsewhere. Compiling inside the test of a definition costs far more than the test, and shows nothing more.

## What to do with what you find

| You find | Do |
|---|---|
| The function is wrong on an ordinary input | keep the test, mark it an expected failure with a line that says why, and report it |
| A signature looks wrong | correct it or raise it; do not write the test to agree with it |
| The mathematics, the signature, the code and a docstring do not agree | report which, and where |
| You cannot tell what the function should do | report it; do not guess |
| An existing test asserts what this page says not to | report it |

Not part of a change made for testing: changing what the library computes, adding a precondition, narrowing an input so that a test passes.

## Mechanics

- `unittest` classes. Each test seeds its own generator (`np.random.default_rng(k)` in `setUp`), so tests do not depend on their order.
- `subTest` labels are builtins (`tests/conftest.py` says why).
- To run a file: `PYTHONPATH=$PWD <env-python> -m pytest tests/uniform/<file> -q`.
- `tools/planted_faults.py <function> <test file>` replaces each argument of the function by its default in turn, and changes what the function returns in ways that are allowed: a nudge at the level of rounding, junk in the padding. An argument whose loss leaves the tests green is one no test notices. It is a check and not a target: a clean table says nothing about the mistakes a script cannot plant. The faults you plant by hand are the ones you thought of when you wrote the tests, so they show little.
