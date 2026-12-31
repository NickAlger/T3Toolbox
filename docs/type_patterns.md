# Type patterns

A **type pattern** states what an argument is, in the part that Python's annotations cannot carry: its shape with
the blocks of leading axes, its dtype, the space it lives in. A signature writes it beside the Python type, as a
[`Spec`](#t3toolbox.backend.base.type_patterns.Spec) in an `Annotated`, and the function's first statement,
[`match_types`](#t3toolbox.backend.base.type_patterns.match_types)`(f, locals())`, **parses** the call: it solves
for every name (the number of modes `d`, each stack, each size) and returns what it found, or refuses with a message
that names the argument.

```python
>>> import numpy as np
>>> from typing import Annotated, Optional, Sequence
>>> from t3toolbox.backend.base.common import NDArray
>>> from t3toolbox.backend.base.type_patterns import Spec, match_types
>>> def number_of_entries(
...         cores:  Annotated[Sequence[NDArray], Spec(len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
... ) -> int:
...     s = match_types(number_of_entries, locals())
...     return int(np.prod(s['C'] + s['n']))
>>> cores = [np.zeros((7, 1, 4, 3)), np.zeros((7, 3, 5, 2))]
>>> number_of_entries(cores)
140
>>> number_of_entries([np.zeros((7, 1, 4, 3)), np.zeros((7, 2, 5, 2))])
Traceback (most recent call last):
    ...
ValueError: number_of_entries: cores[1] and cores[0] disagree on r[1].
    cores[1]  has shape (7, 2, 5, 2)  so r[1] = 2   [len=d, elm_shape=C+(r[i], n[i], r[i+1])]
    cores[0]  has shape (7, 1, 4, 3)  so r[1] = 3   [len=d, elm_shape=C+(r[i], n[i], r[i+1])]

```

The same pattern can be written as one string and given in the call, which is how this page shows the language
(sections 1 to 6); how a signature states it is section 7.

```python
>>> s = match_types('my_function', cores=(cores, 'len=d, elm_shape=C+(r[i], n[i], r[i+1])'))
>>> s['d'], s['C'], s['n'], s['r']
(2, (7,), (4, 5), (1, 3, 2))

```

The language and the parser are public: you can use them in your own code. How to read the signatures of the
library: [How to read T3Toolbox signatures](reading_signatures.md).

## 1. The parts of a pattern

    [name ':'] [space ','] member ('|' member)* [';' note]         member:  None | 'a string' | [tags ','] body

| Part | Example | Says |
|---|---|---|
| name | `z`, `the carry` | what the thing is, in a word or a few |
| space | `P⊗V_i*`, `X`, `Y*` | the space it lives in: which axes are jets, which are covectors. Stored, and not used by the parser |
| tags | `HOST int`, `bool`, `ragged or uniform` | a host numpy array; a dtype kind (`bool`, `int`, `float`); that either form is taken (section 5) |
| body | `len=d, elm_shape=C+(n[i], N[i])` | the container and the shape (section 2) |
| note | `; in descending order` | free words, for what the language does not state |

Only a body is required. Most patterns have one member. Where there are several, joined by `|`, the argument is
one of them (section 4), and tags sit in the member they describe:
`None | ragged or uniform, len=d, elm_shape=F+~W+(N[i],)`. The declared spaces are `P`, `V_i`, `X`, `Y`, `E`, each
with its dual (`P*`), and `ℝ` and `index^d`.

In a signature the name, the space, the tags and the body are the fields of a `Spec`. The Python type beside it
says the form (section 5) and the alternatives `None` and quoted strings, and a note is a trailing comment (section 7).

## 2. Bodies

| Body | Matches | Example |
|---|---|---|
| `shape=` expr (the keyword may be left out) | one array; a Python number is an array of shape `()` | `shape=K+C+(a, b)` |
| `len=` L `, elm_shape=` expr | a tuple or a list of arrays; `i` is the position | `len=d, elm_shape=C+(r[i], n[i], r[i+1])` |
| `(` names `)`, `each len=` L (or `lens` L, L), `elm_shapes` expr, expr | a tuple of named parts, each a sequence of arrays | `(V, H), each len=d, elm_shapes K+C+(nU[i], N[i]), K+C+(rL[i], nD[i], rR[i+1])` |
| `shape=` expr `, real=` ... or `, value=` ... | a uniform array, or a mask (section 5) | `shape=(d,)+C+(n, N), real=(mn[i], N[i])` |
| `value=` expr | a sequence of integers (a tuple, a list, a `range`, a numpy or concrete jax integer array; not booleans, and not a traced value), read as a shape would be | `value=(N[0],...,N[d-1])`, `value=C` |
| `len=` L `, elm_value=` expr | a sequence of integer tuples | `len=d, elm_value=(rL[i], nD[i], rR[i+1])` |
| `len=` L | an ordered collection with a length (a tuple, a list, a string, a range, an array of one axis or more; not a set or a generator); only its length is read | `len=d+1` |
| member `\|` member ... | one of several; a member may be `None` or a quoted string (section 4) | `'ones' \| None \| (r[0],) \| C+(r[0],)` |

A length L is `d`, `d+1`, `d-1`, an integer, or another name. A tuple whose parts are of different sorts is built in
code, with [`tuple_pattern`](#t3toolbox.backend.base.type_patterns.tuple_pattern).

In a `Spec` the keywords of a body are its fields, `Spec(len='d', elm_shape='C+(r[i], n[i], r[i+1])')`; a tuple of
named parts is a `Tuple` of annotations, each with a named `Spec` (section 7).

## 3. Shapes

A shape is terms joined by `+`, read left to right along the array's axes.

| Term | Is | Example |
|---|---|---|
| a name outside parentheses | a **group**: a block of zero or more axes | `C`, `W`, `stack` |
| `~` and a group | the same block, where each axis may have the group's size or 1 | `~C` |
| names inside parentheses | single axes; an integer is an axis of that size | `(a, 3, b)`, `(n,)`, `()` |
| `N[i]`, `r[i+1]` | member `i` (or `i+1`) of a **family** of sizes, in a sequence | `(r[i], n[i], r[i+1])` |
| `r[0]`, `r[d]`, `r[d-1]` | a member at a fixed place | `(r[0],)` |
| `(N[0],...,N[d-1])`, `(r[0],...,r[d])` | a whole family written out: `d` axes, or `d+1` | `C+(N[0],...,N[d-1])` |
| sizes joined by `+` and `*` | one axis whose size is worked out from others | `(n[i]+ny[i], N[i])`, `(2*a+1,)` |
| a group with `[i]` | a group per mode | `F_in[i]` |
| a term in brackets | a term that is present or absent (section 4) | `[(r[0],)]`, `[W if not sum_over_samples]` |

**Every name has one value across the call.** The first argument that shows a name binds it, and every later
sighting is compared with it, exactly; only a group marked `~` may differ, by axes of size 1.

**A size that is worked out from others is checked, and never solved for**: every size in it must be known from the
rest of the call. It is for what a function returns, where the ranks of a sum of tensors add. In the annotation of a
parameter it is refused: there each size is a name.

```python
>>> s = match_types('join', a=(np.zeros(3), '(m,)'), b=(np.zeros(4), '(n,)'), joined=(np.zeros(7), '(m+n,)'))
>>> match_types('join', a=(np.zeros(3), '(m,)'), b=(np.zeros(4), '(n,)'), joined=(np.zeros(8), '(m+n,)'))
Traceback (most recent call last):
    ...
ValueError: join: joined has shape (8,): axis 0 is 8, where its pattern says m+n = 3+4 = 7  [shape=(m+n,)]

```

**The numbers of axes are solved first, and never guessed from sizes.** Each array gives one equation: its number
of axes is the number of its single axes plus the lengths of its groups. Here `K` is what the first chain's stack
has beyond the second's:

```python
>>> A = [np.zeros((9, 2, 1, 4, 3)), np.zeros((9, 2, 3, 5, 1))]
>>> B = [np.zeros((2, 2, 4, 6)), np.zeros((2, 6, 5, 2))]
>>> s = match_types('zipper', coresA=(A, 'len=d, elm_shape=K+C+(rA[i], n[i], rA[i+1])'),
...                 coresB=(B, 'len=d, elm_shape=C+(rB[i], n[i], rB[i+1])'))
>>> s['K'], s['C'], s['rA'], s['rB']
((9,), (2,), (1, 3, 1), (2, 6, 2))

```

When the arrays do not say where a run of adjacent groups splits, the run is carried as one block, under its whole
name, and asking for one of its parts raises. This is allowed, and worth a second look: the function cannot tell
those groups apart. (A run with no axes at all is not a block: each of its groups is `()`.)

```python
>>> r = [np.zeros((3, 7, 5, 2, 10)), np.zeros((3, 7, 5, 2, 11))]
>>> s = match_types('data_metric', r=(r, 'len=d, elm_shape=F+W+K+C+(N[i],)'), given={'F': (3,)})
>>> s['W+K+C'], s['N']
((7, 5, 2), (10, 11))
>>> s['W']
Traceback (most recent call last):
    ...
ValueError: W is inside the block W+K+C = (7, 5, 2): the arguments do not determine where the block splits. Read the block whole, or settle the split with a value in given.

```

`given=` passes what is known beforehand, by name: a size, a group (above, the jet axes `F`, which need arithmetic
on `order` first), a family's sizes, or a flag (section 4). Any other undetermined count is refused, and the
message names the `given` that would settle it. The jet blocks `F` and `F_in[i]` of one call always have the same
number of axes; their sizes may differ.

## 4. Tags, guards and alternatives

A **tag** is a property of the whole call with two values. A bracketed term reads one: it is present or absent,
decided before any shape is matched.

| Tag | Set by | Read by |
|---|---|---|
| `left_open`, `right_open` | an argument named `left_boundary` or `right_boundary`, `incoming_left` or `incoming_right`: the end is open if and only if it is `'open'` (or a boolean of the tag's name in `given`) | a bracketed leg with nothing else written, `[(r[0],)]`, `[(r[d],)]`: present at an open end ([Boundary legs](boundary_legs.md)); or a guard, `[(r,) if left_open]`, where the leg is as wide as the padding |
| a flag | a boolean in `given`, or the parameter of that name in `match_types(f, locals())` | a term that writes its guard, `[W if not sum_over_samples]` |
| `form` | the containers of the arguments that say `ragged or uniform` | section 5 |

```python
>>> dense = 'shape=C+[(r[0],)]+(N[0],...,N[d-1])+[(r[d],)]'
>>> left = "'open' | 'ones' | (r[0],) | C+(r[0],)"
>>> s = match_types('to_dense', cores=(cores, 'len=d, elm_shape=C+(r[i], n[i], r[i+1])'),
...                 left_boundary=(np.ones((7, 1)), left), right_boundary=('open', "'open' | 'ones'"),
...                 result=(np.zeros((7, 8, 9, 2)), dense))
>>> dict(s.tags), dict(s.took), s['N']
({'left_open': False, 'right_open': True}, {'right_boundary': "'open'", 'left_boundary': 'shape=C+(r[0],)'}, (8, 9))

```

A bracketed leg is present exactly where its end is open, whatever its family. (At a frame each end has a second,
far leg, `rR[0]` and `rL[d]`; it is an axis of no argument today, and is not written in brackets.)

**Alternatives** are told apart by sort, then by number of axes, never by sizes: `None` takes `None`, a string
the quoted string equal to it, a tuple or a list the member that is a sequence or a tuple of parts, and an array
the first array member whose number of axes fits, with the groups as the other arguments solved them. A member that
states only a length, `len=d`, also takes any other string, a range, and an array that no member with axes takes
(`None | int, shape=() | len=d` sends `3` to the integer and `np.array([3, 4])` to the length). So at most
one member takes a tuple, and of two array members one is the other with more leading groups (`(r[0],)`,
`C+(r[0],)`, `W+C+(r[0],)`); a pattern whose members cannot be told apart is refused when it is read. `took`
records the choice, as the member's text.

```python
>>> coordinates = 'None | (V, H), each len=d, elm_shapes K+C+(n[i],), K+C+(r[i], r[i+1])'
>>> match_types('f', coordinates=(None, coordinates)).took['coordinates']
'None'
>>> s = match_types('f', coordinates=(([np.zeros((5, 4))], [np.zeros((5, 2, 3))]), coordinates))
>>> s['K+C'], s['n'], s['r']
((5,), (4,), (2, 3))

```

The choice by number of axes needs only what it depends on. An axis at a fixed place is one axis whatever `d` is,
so `(r[d],) | stack+(r[d],)` is chosen without knowing `d`; the size is then returned under its name as written,
`s['r[d]']`, since its place in the family `r` is not known.

## 5. Ragged and uniform

An edge of a tensor network carries an index set. A **ragged** object is a tuple or a list of arrays, and gives the set as a
size, `n[i]`: `len=d, elm_shape=C+(n[i], N[i])`. A **uniform** object is one array whose first axis is the modes, and gives it as
a padded width and a mask that says which slots are real. So a uniform array states its own shape, and which mask is on each axis:

| Written | Means |
|---|---|
| `shape='(d,)+C+(r, n, r)'` | the array's shape. Its first axis is the modes; `n` and `r`, with no index, are padded widths, the same for every mode |
| `real='(mr[i], mn[i], mr[i+1])'` | for mode `i`, which slots of each of the last axes are real: a mask, whose name begins with `m`, or a size, `N[i]`, for the first `N[i]` |
| `value='mr'`, on a boolean array | this array is the mask `mr`: its entry `i` is `mr[i]`. `value='mr[i+1]'` is shifted by one |
| `mnA⊕mnB` | masks joined end to end, the padding included. The widths add, `(nA+nB,)` |
| `mnA⊗mnB` | their Kronecker product, in that order. The widths multiply, `(nA*nB,)` |

A mask is named `m` and the letter its rank has on a ragged object: `mn`, `mrL`, `mn_other`. In one call, a letter is one padded
width and a name is one mask, slot by slot; a mask over the stack `C` serves an array over `K+C`. Joined and multiplied masks
are for returns.

Counting the real slots of a mask gives the size: where a call also shows the ragged size `n[i]`, the mask `mn[i]` has that many
real slots. A match returns the true mode sizes `N`, which a uniform object holds as integers, and the padded widths in `pads`, per
argument; the ranks stay with the masks.

```python
>>> from t3toolbox.backend.base.type_patterns import tuple_pattern
>>> FACTORS = tuple_pattern(tucker_supercore='shape=(d,)+C+(n, N), real=(mn[i], N[i])',
...                         shape='value=(N[0],...,N[d-1])',
...                         tucker_edge_mask='bool, shape=(d,)+C+(n,), value=mn')
>>> a, b = np.array([[True, True, False]] * 2), np.array([[True, False, True]] * 2)
>>> s = match_types('my_function', x=((np.zeros((2, 3, 6)), (4, 5), a), FACTORS))
>>> dict(s.sizes), dict(s.pads['x'])
({'d': 2, 'C': (), 'N': (4, 5)}, {'n': 3, 'N': 6})
>>> match_types('my_function', x=((np.zeros((2, 3, 6)), (4, 5), a), FACTORS), y=((np.zeros((2, 3, 6)), (4, 5), b), FACTORS))
Traceback (most recent call last):
    ...
ValueError: my_function: y.tucker_edge_mask and x.tucker_edge_mask disagree on the mask mn[0]: which slots are real.
    101  y.tucker_edge_mask
    110  x.tucker_edge_mask

```

A T3 of the library in both forms (`T3` and `UNIFORM_T3` are the patterns of their `.data`):

```python
>>> import t3toolbox.tucker_tensor_train as t3
>>> import t3toolbox.uniform_tucker_tensor_train as ut3
>>> from t3toolbox.backend.algebra.algebra_types import T3, UNIFORM_T3
>>> np.random.seed(0)
>>> x = t3.TuckerTensorTrain.randn((10, 11, 12), (3, 4, 5), (1, 2, 6, 1), stack_shape=(7,))
>>> ux = ut3.UniformTuckerTensorTrain.from_t3(x)
>>> s = match_types('my_function', x=(x.data, T3), ux=(ux.data, UNIFORM_T3))     # the masks have n[i] and r[i] real slots
>>> s['N'], s['n'], s['r'], dict(s.pads['ux'])
((10, 11, 12), (3, 4, 5), (1, 2, 6, 1), {'n': 5, 'N': 12, 'r': 6})

```

**Either form.** Some functions take a sequence of arrays or one array, without masks: `ragged or uniform, len=d,
elm_shape=C+(r[i], n[i], r[i+1])`. The container decides, the arguments of one call that say so must agree, and the tag `form`
reports which. On one array an axis written with a family is then padded: one width for the whole family, at least every true size
that is known. In a signature this is the Python type `RaggedOrUniform` (section 7).

## 6. What `match_types` returns, and what it refuses

The result is a [`TypeMatch`](#t3toolbox.backend.base.type_patterns.TypeMatch): four read-only mappings of plain
values.

| Field | Holds |
|---|---|
| `sizes` | `d`; each group, a tuple; each size, an integer; each family, a tuple over its members, with `None` for a member no argument showed. A family indexed from `d` (written whole, with `[d]`, or with `[i]` in a sequence of `d` or `d+1`) has `d` members, or `d+1` when it is indexed up to `d`; any other family has the members its arguments show. A size at `r[d]` where `d` is not known is under `'r[d]'` |
| `tags` | section 4 |
| `pads` | section 5 |
| `took` | for an argument with alternatives, the text of the one it took |

`s[name]` reads `sizes`, then `tags`. A name nothing bound raises `KeyError`.

A value that does not fit raises `TypeError` (a wrong container) or `ValueError` (a wrong count, number of axes,
size or dtype). Such a refusal starts with the calling function's name and names the argument as you would write
it. Two arguments that disagree, on a size or on a count, are both shown and neither is presumed:

```python
>>> y = t3.TuckerTensorTrain.randn((10, 11, 13), (2, 2, 2), (1, 2, 2, 1), stack_shape=(7,))
>>> match_types('t3_inner', x=(x.data, T3.renamed(n='nx', r='rx')), y=(y.data, T3.renamed(n='ny', r='ry')))
Traceback (most recent call last):
    ...
ValueError: t3_inner: y.tucker_cores[2] and x.tucker_cores[2] disagree on N[2].
    y.tucker_cores[2]  has shape (7, 2, 13)  so N[2] = 13   [len=d, elm_shape=C+(ny[i], N[i])]
    x.tucker_cores[2]  has shape (7, 5, 12)  so N[2] = 12   [len=d, elm_shape=C+(nx[i], N[i])]

```

An argument with the wrong number of axes is told how many its pattern needs, from what the arguments before it
settled ("at least" where a group of its pattern is not yet known):

```python
>>> match_types('f', x=(x.data, T3), w=(np.zeros((2, 5)), 'shape=K+C+(a, b)'))
Traceback (most recent call last):
    ...
ValueError: f: w has shape (2, 5): 2 axes, where its pattern needs at least 3: C has 1 axis (from x.tucker_cores, x.tt_cores)  [shape=K+C+(a, b)]

```

Where an argument's pattern has a bracketed term that is present in this call, the refusal adds a line saying so:
`left_boundary is 'open', so c carries the leg (r[0],)`.

A pattern that cannot be read raises `SyntaxError`, and so does a call whose patterns contradict each other: those
are mistakes in the calling function, not in its caller. A named pattern is read when its module is imported, a
string in a call when the call first runs; the message starts with `type pattern '...'`. One mistake is caught
only at the call: a body of one field `NAME = words` reads as documentation of a `given`, so a misspelled keyword
(`shapes=C+(a,)`) is refused when the pattern is passed for a value. Reading the result has errors of its own
(`s['W']` above), which start with the name asked for.

It reads containers, shapes, dtypes, integers, `None` and strings, and never an array's values. So under
`jax.jit` it runs once, at trace time, and under `jax.vmap` it sees the arrays without the mapped axis. Its cost
goes by the number of arrays, not their sizes, and a call on shapes seen before is answered from a cache.

## 7. In a signature

A function states each argument's pattern beside its Python type, `Annotated[<Python type>, Spec(...)]`, and parses
its call in its first statement, `s = match_types(f, locals())`. A user's function is written the same way as the
library's.

**A `Spec`** holds the parts of section 1 as fields, each a string of the language, given by name:

| Field | Says | Example |
|---|---|---|
| `shape`, `real` | a uniform array: its own shape, its first axis the modes, and which slots of its last axes are real (section 5) | `Spec(shape='(d,)+C+(n, N)', real='(mn[i], N[i])')` |
| `shape`, `value` | a mask of a uniform object, by its name | `Spec(tags='bool', shape='(d,)+C+(n,)', value='mn')` |
| `shape` | the axes of one array; alternatives joined by `\|` | `Spec(shape='K+C+(a, b)')`, `Spec(shape='(r[0],) \| C+(r[0],)')` |
| `len`, `elm_shape` | a sequence of arrays: its length, and the axes of array `i` | `Spec(len='d', elm_shape='C+(r[i], n[i], r[i+1])')` |
| `value` | integers, read as the sizes they are | `Spec(value='(N[0],...,N[d-1])')` |
| `len`, `elm_value` | a sequence of tuples of integers | `Spec(len='d', elm_value='(rL[i], nD[i], rR[i+1])')` |
| `len` alone | an ordered collection of which only the length is stated | `Spec(len='d+1')` |
| `bounds` | on an argument, beside any of these: one named size is at least another (below) | `Spec(value='(nD[0],...,nD[d-1])', bounds='nD >= old_nD')` |
| `tied_by` | beside the type of a sequence: which of its members are equal, by the labels in another argument (below) | `Spec(len='d', elm_shape='C+(n[i], N[i])', tied_by='g')` |
| `name` | what to call it; each part of a tuple needs one, and refusals use it (`frame.down[1]`) | `Spec(name='down', ...)` |
| `name` alone | beside a tuple of parts: the name of a part that is itself a tuple (a uniform T3's masks) | `Annotated[Tuple[...], Spec(name='masks')]` |
| `space` | the space it lives in; not used by the parser | `Spec(space='P⊗V_i', ...)` |
| `tags` | the dtype kind, `HOST` (a numpy array also under jax), or both | `Spec(tags='HOST int', ...)` |
| `frame`, `point`, `properties`, `limitations` | what holds of an object as a whole, in a `Spec` of their own (below) | `Spec(frame='F', properties='orthonormal frame')` |

A `Spec` that cannot be read, or whose fields do not go together, raises `SyntaxError` when it is made, so when its
module is imported. Words on the letters (`n[i] = nD[i] + nU[i]`) are not a type: they go in a trailing comment.

**A bound**, `bounds='A >= B'`, says that one size is at least another. `A` and `B` are two sizes, or two families of one length, that the arguments
name; families are compared entry by entry:

```python
>>> def added_ranks(
...         cores:  Annotated[Sequence[NDArray], Spec(len='d', elm_shape='C+(old_n[i], N[i])')],
...         ranks:  Annotated[Sequence[int], Spec(value='(n[0],...,n[d-1])', bounds='n >= old_n')],
... ):
...     s = match_types(added_ranks, locals())
...     return tuple(n - old_n for n, old_n in zip(s['n'], s['old_n']))
>>> added_ranks([np.zeros((2, 5)), np.zeros((3, 6))], (4, 3))
(2, 0)
>>> added_ranks([np.zeros((2, 5)), np.zeros((3, 6))], (4, 2))
Traceback (most recent call last):
    ...
ValueError: added_ranks: ranks: n[1] = 2 is less than old_n[1] = 3   [bounds=n >= old_n]

```

There is no other form: no number, no arithmetic, no `<=` (write it the other way around), and none on a return. A size that no argument given has
is not compared. The ranks of a uniform object are in its masks and are not sizes of the signature, so a bound does not reach them.

**Tied members**, `tied_by='g'` on a sequence `x`, says that `x[i] = x[j]` whenever `g[i] = g[j]`. `g` is the `name=` of the one argument that holds the labels, a
sequence as long as `x`. Where that argument is `None`, it says nothing:

```python
>>> def scaled(
...         factors:  Annotated[Sequence[NDArray], Spec(len='d', elm_shape='(n[i], N[i])', tied_by='g')],
...         sharing:  Optional[Annotated[Sequence, Spec(name='g', len='d')]] = None,
... ) -> Annotated[Sequence[NDArray], Spec(len='d', elm_shape='(n[i], N[i])', tied_by='g')]:
...     match_types(scaled, locals())
...     return [2.0 * B for B in factors]
>>> A, B = np.ones((2, 5)), np.ones((3, 5))
>>> len(scaled([A, B, A], ('a', 'b', 'a'))), len(scaled([A, B, B]))
(3, 3)
>>> scaled([A, B, B], ('a', 'b', 'a'))
Traceback (most recent call last):
    ...
ValueError: scaled: factors: members 0 and 2 are tied by sharing, and have shapes (2, 5) and (3, 5)

```

`x` is a tuple or a list, or one array whose first axis is the sequence, as on the uniform layer. `match_types` checks what it can read: tied integers are equal, tied arrays have equal
shapes, tied masks have equal real slots, unless they are traced. It does not read the numbers of an array, so arrays of one shape are taken to be tied as stated. On a return, test mode compares the numbers too.

**The Python type** says the rest:

| Python type | Is |
|---|---|
| `Annotated[Sequence[NDArray], Spec(len=..., elm_shape=...)]`, or `Tuple[NDArray, ...]` | ragged: a tuple or a list of arrays |
| `Annotated[NDArray, Spec(shape='(d,)+...', real=...)]` | uniform: one array, its first axis the modes (section 5) |
| `Annotated[RaggedOrUniform, Spec(len=..., elm_shape=...)]` | either; the same form in every argument so annotated, and `s['form']` says which |
| `Annotated[NDArray, Spec(shape=...)]` | one array |
| `Tuple[Annotated[..., Spec(name='V', ...)], Annotated[..., Spec(name='H', ...)]]` | a tuple of named parts |
| `Union[Literal['ones'], ..., BoundaryMessage]`, a dataclass whose fields state no types | an object of the class, as it is: the function that reads it checks it |
| `Union[...]`, `Optional[...]` | alternatives (section 4); `None`, `Literal['ones']` and `int` (one integer) in it are alternatives too |
| a class whose fields state their types | an object of it (below) |

`NDArray` and `RaggedOrUniform` are in `t3toolbox.backend.base.common`. A parameter whose annotation states no pattern is not
read, but for the boundary arguments, whose `'open'` sets a tag (section 4), and for an `int` (below).

```python
>>> from t3toolbox.backend.base.common import RaggedOrUniform
>>> def form_and_length(
...         cores:  Annotated[RaggedOrUniform, Spec(len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
... ):
...     s = match_types(form_and_length, locals())
...     return s['form'], s['d']
>>> form_and_length(cores)
('ragged', 2)
>>> form_and_length(np.zeros((2, 7, 3, 5, 3)))
('uniform', 2)

```

**Objects.** A class (a dataclass) states its types once, on its fields, as `TuckerTensorTrain` does:

    tucker_cores:  Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='C+(n[i], N[i])')]
    tt_cores:      Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='C+(r[i], n[i], r[i+1])')]

An object of the class is then a tuple of parts, one for each such field, and `match_types` takes the fields of the
value:

- the class's name alone, `x: TuckerTensorTrain` (or `'TuckerTensorTrain'`), has the letters of the fields;
- a method's `self`, which has no annotation, is an object of the method's class, with the same letters;
- an object whose letters differ has them written out beside the class, one `Spec` for each field, by name; a
  field with parts of its own (a tangent's `frame`, its pair of coordinates) takes one `Spec` for each part, by its
  path, `Spec(name='frame.left_tt_cores', ...)`;
- in a `Union` of several such classes, `Union[TuckerTensorTrain, UniformTuckerTensorTrain]`, the class of the value
  says which is meant, and the value is matched against that one's pattern;
- a class beside a sequence of arrays, `Union[Annotated[Sequence[NDArray], Spec(...)], PackedVectors]`, is told apart
  the same way, in a parameter and in a field of a class: an object of the class, or else a tuple or a list;
- in the annotation of a return the same holds: the class's name alone has the class's letters, so the same sizes
  as `self`; a result whose sizes are its own (a sum's ranks, an SVD's) has them written out.

```python
>>> import t3toolbox.tucker_tensor_train as t3
>>> def tucker_ranks(
...         x: t3.TuckerTensorTrain,
...         y: Annotated[
...             t3.TuckerTensorTrain,
...             Spec(name='tucker_cores', len='d', elm_shape='C+(ny[i], N[i])'),
...             Spec(name='tt_cores',     len='d', elm_shape='C+(ry[i], ny[i], ry[i+1])')
...         ],
... ):
...     s = match_types(tucker_ranks, locals())
...     return s['n'], s['ny']
>>> np.random.seed(0)
>>> x = t3.TuckerTensorTrain.randn((10, 11, 12), (3, 4, 5), (1, 2, 6, 1))
>>> tucker_ranks(x, t3.TuckerTensorTrain.randn((10, 11, 12), (2, 2, 2), (1, 2, 2, 1)))
((3, 4, 5), (2, 2, 2))
>>> tucker_ranks(x, t3.TuckerTensorTrain.randn((10, 11, 13), (2, 2, 2), (1, 2, 2, 1)))
Traceback (most recent call last):
    ...
ValueError: tucker_ranks: y.tucker_cores[2] and x.tucker_cores[2] disagree on N[2].
    y.tucker_cores[2]  has shape (2, 13)  so N[2] = 13   [len=d, elm_shape=C+(ny[i], N[i])]
    x.tucker_cores[2]  has shape (5, 12)  so N[2] = 12   [len=d, elm_shape=C+(n[i], N[i])]

```

**The call.** `match_types(f, locals())` takes the parameters of `f` whose annotation carries a pattern, and each
value by name from the mapping, and ignores everything else in it but for the integers (below). It is the first statement, so that it sees the
arguments as they were passed. Its messages start with the function's qualified name. Beside the mapping it takes

- `given=`, for what needs arithmetic first (the jet axes `F` from `order`);
- `notes={'cores': 'Make them with ...'}`, a sentence added to the refusals of that argument, for a way out that
  only you know;
- `who=`, the name messages start with, where a function speaks for its caller;
- `first=('sample',)`, arguments to read before the others: where numbers of axes contradict each other, the refusal
  names the argument read later, so the reference that the others are checked against is read first;
- `name=(value, pattern)`, as in sections 1 to 6, for a value that is not a parameter.

**Integers.** Where the annotation of any parameter says `int`, `match_types(f, locals())` asks for one, also where no `Spec`
stands beside it: `int`, `Optional[int]`, each member of a `Sequence[int]` or a `Tuple[int, ...]`, and `int` in a `Union`, where a
value has to fit one of the members. An integer is a value of integer dtype that is not a boolean: a Python `int`, a numpy integer,
an integer array of no axes, a traced integer. An integer array of one axis is a sequence of them. Anything else is a `TypeError`,
a whole float included.

```python
>>> from typing import Optional
>>> def leading_rows(x: Annotated[NDArray, Spec(shape='(m, n)')], k: Optional[int] = None):
...     match_types(leading_rows, locals())
...     return x[:k]
>>> leading_rows(np.zeros((5, 2)), np.int64(3)).shape
(3, 2)
>>> leading_rows(np.zeros((5, 2)), 3.0)
Traceback (most recent call last):
    ...
TypeError: leading_rows: k must be an integer or None; got 3.0, a float

```

The other plain types (`bool`, `float`, `str`, an array with no `Spec`) are for the reader, and are not checked. Nor are the
fields of an object that have no `Spec`.

The return's annotation is not read: a call is not matched against it (the test suite's test mode matches returns).
Nor are `typing.overload` stubs, the cases of a function whose return depends on what an argument is
(`TuckerTensorTrain.__add__`: another T3, a number, a dense tensor); test mode matches each call against the first
case that fits it.
A condition the language does not state (a size that must be 1; two families that must agree at one place) is one
line of Python on the result.
[`signature_patterns`](#t3toolbox.backend.base.type_patterns.signature_patterns) shows what is read:

```python
>>> from t3toolbox.backend.base.type_patterns import signature_patterns
>>> for name, pattern in signature_patterns(tucker_ranks).items():
...     print(name, '|', pattern.text)
x | (tucker_cores, tt_cores), each len=d, elm_shapes C+(n[i], N[i]), C+(r[i], n[i], r[i+1])
y | (tucker_cores, tt_cores), each len=d, elm_shapes C+(ny[i], N[i]), C+(ry[i], ny[i], ry[i+1])

```

**Named patterns**, for the form with patterns in the call: the library's objects have them, each describing the
`.data` tuple of its class (`T3`, `FRAME`, `CENTERS`, `COORDINATES`, the weights, the boundary arguments and the
uniform twins in [`algebra_types`](#t3toolbox.backend.algebra.algebra_types); the input jets, an index, the values,
the data and the weights of the sampling layer in
[`sampling_types`](#t3toolbox.backend.sampling.sampling_types)). A second operand takes one with its own letters,
`T3.renamed(n='ny', r='ry')`, and [`type_pattern`](#t3toolbox.backend.base.type_patterns.type_pattern) reads a
string once into a [`TypePattern`](#t3toolbox.backend.base.type_patterns.TypePattern), with its parts as plain data.

**What holds of an object as a whole** stands in a `Spec` of its own beside the class, or beside the `Union` of the ragged
and the uniform class where nothing differs between them. It is new, and so far only the geometries (`t3toolbox.manifold`)
state it:

```python
def riesz(
        self,
        g: Annotated[Union[T3Cotangent, UT3Cotangent], Spec(frame='F', properties='orthonormal frame')],
) -> Annotated[Union[T3Tangent, UT3Tangent], Spec(frame='F', properties='gauged')]:
```

| Field | Says |
|---|---|
| `frame='F'` | the objects with one letter are at one frame. Two letters may be one frame or two |
| `point='X'` | the objects with one letter belong to one point: a base point, the T3 it represents, what was computed from it |
| `properties=` | words from a closed list, with commas between them. On an argument, what must hold; on a return, what does |

| Property | Of | Says |
|---|---|---|
| `orthonormal frame` | a frame, a base point, a tangent or cotangent (its frame) | each of the four stores is orthogonal in its direction |
| `orthogonal(tt[i])`, `orthogonal(tucker[i])` | a T3 | every other core is orthogonal towards this one. `orthogonal(tt[d-1])` is left-orthogonal form, `orthogonal(tt[0])` right-orthogonal form |
| `tied` | a T3, a frame, a base point, a tangent, a corewise vector | tied within each sharing group |
| `gauged` | a tangent | its coordinates satisfy the gauge conditions |
| `minimal ranks` | a T3 | its ranks are the structural minimum, its boundary legs as they are (with sharing, the shared one) |
| `minimal ranks(N[i])` | the masks of a T3, alone | the ranks they mark are minimal for the mode sizes `N[i]`: the shape of the same signature with `value='(N[0],...,N[d-1])'` |
| `prefix masks` | a uniform object, or its masks | on every Tucker edge and interior bond the real slots come first, and the padding after them. The two boundary legs may have their real slots anywhere (of a frame: `left[0]` and `right[d]`) |
| `squashed` | a T3, a frame, a base point, or the masks of one | both boundary legs have size 1, whichever slot that is on the uniform layer |

**A property is about the slots that `real=` names.** Without `real=`, it is about every slot. So a function may take or return the cores and their
masks as separate values, and still say that the cores are orthogonal: `real='(mq[i], mm[i], mq[i+1])'` names the masks, and the arrays with
`value='mm'` and `value='mq'`, wherever they stand in the signature, are those masks.

```python
def ut3svd(...) -> Tuple[
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mm[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mq[i], mm[i], mq[i+1])')],
        ],
        Spec(properties='orthogonal(tt[d-1])')    # on the slots mm, mq
    ],
    Tuple[
        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mm')],
        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mq')],
    ],
    ...
```

`prefix masks` leaves the boundary legs out because their slots are not the library's to order. An interior edge is a basis that an
SVD may choose, so a function can put its real slots first, and can ask for it. Slot `k` of a leg is component `k` of what the caller
joins to it ([Boundary legs](boundary_legs.md)).

On the uniform layer the masks hold the ranks. So where the arrays and the masks are values of their own, `squashed`, `prefix masks` and
`minimal ranks(N[i])` stand on the masks, and what is about the numbers, `tied`, `gauged` and the orthogonality, on the arrays. Whether ranks are
minimal depends on the mode sizes as well, which masks do not have; the name says where they are.

A property may end in a condition: `gauged if not entrywise` reads the argument `entrywise`, and on a return
`minimal ranks if x` says that the result has the property if the argument `x` has it. An argument that is not a flag counts
as given when it is not `None`: `tied if sharing`. For "a or b" the word is repeated: `squashed if rtol, squashed if atol`.

Where the property asked of the argument is another one, the return names it, `P if x is Q`: the result has `P` if the argument `x` has `Q`.
A letter in `orthogonal(tt[...])` is one of the signature's: `d` is the length of the argument, and a piece whose type has `len='e'` is
left-orthogonal as `orthogonal(tt[e-1])`. So a T3 states of `reverse`, and of `segment`:

```python
Spec(properties='orthogonal(tt[d-1]) if self is orthogonal(tt[0]), orthogonal(tt[0]) if self is orthogonal(tt[d-1])')
Spec(properties='orthogonal(tt[0]) if self, orthogonal(tt[e-1]) if self is orthogonal(tt[d-1])')
```

`P` and `Q` are words of the list, and `Q` one that `x` can have. The form is for returns; on an argument it is refused, since a property there is
what must hold.

`limitations=` takes the same words, on an argument: what the implementation asks for and the mathematics does not,
`Spec(limitations='squashed')`. It is checked in the same way, and a search for it lists what could be lifted. A property or a
limitation may also stand beside the raw data of an object, `Annotated[Tuple[...], Spec(limitations='squashed')]`.
`frame=` and `point=` stand beside a class only; that raw centers belong to a raw frame is a comment.

**A function that takes no stack says so with an equation**, `C=()`, among the words of `limitations=`, or of `properties=` where the
mathematics asks for it. The left side is any group of axes that an argument of the signature writes: `K=()`, `S=()`, `F=()`; the right side is `()`, and
no other. It takes the conditions that the words take. The shapes keep the letter, and the equation says when it is empty:

```python
>>> def total(
...         X:     Annotated[NDArray, Spec(shape='C+(m, n)'), Spec(limitations='C=() if rtol')],
...         rtol:  Optional[float] = None,
... ):
...     return match_types(total, locals(), notes={'X': 'Take the elements one at a time.'})['C']
>>> total(np.zeros((7, 4, 5))), total(np.zeros((4, 5)), rtol=0.1)
((7,), ())
>>> total(np.zeros((7, 4, 5)), rtol=0.1)
Traceback (most recent call last):
    ...
ValueError: total: X has shape (7, 4, 5): 3 axes, where its pattern needs 2: C has 0 axes (from C=() if rtol, a limitation of X)  [shape=C+(m, n)]
    Take the elements one at a time.

```

`match_types` solves with it as with a value in `given`, so it also splits a run of groups: `W+K+C` with `K=(), C=()` is all `W`. A `given` that
gives the same group axes is refused. An equation is of one argument, and holds in a call where that argument is given; in a `Union` of classes that
state it one by one, where the value is of that class. It stands beside the whole annotation, whatever that is: one array, a sequence, a tuple of parts
(not one of its parts), a class, a `Union` of them, a method's `self`. It does not stand on a return, which is written without the letter instead.

What shapes and masks decide, `match_types` checks, in every mode: `minimal ranks`, `prefix masks`, `squashed`, and that arguments at one
frame `F` have one structure. An argument at another frame `G`, named by its class alone, has ranks of its own (`rL_G`, `nD_G`);
the two frames share `N` and the stacks. What needs the numbers, `safety.check_numerical_properties(f, locals())` checks in safe
mode, on the next line: that the arguments at one frame are at the same one, `orthonormal frame`, `tied`, and left- and right-orthogonal form. The rest is stated for
the reader; its docstring says which.

## 8. Exact contractions

[`contract`](grouped_contractions.md) and `jet_contract` are exact in the same sense: on a labelled axis (a group
letter such as `W`, `K`, `C`, or a single letter), a size of 1 on one operand against another size on another
operand is refused, naming the string, the operands and the axis, unless the string marks that operand's group with
`~`, as in `'Caib,P~WCi,PWKCb->PWKCa'`: there, as in a pattern, each axis of the group may have the group's size
or 1. The jet group `P` of `jet_contract` takes no mark; each operand's jet sizes are its own. The check reads
shapes only and is cached on them. How to write the mark, with an example: [Sizes are
exact](grouped_contractions.md#sizes-are-exact).
