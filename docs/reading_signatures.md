# How to read T3Toolbox signatures

A signature says what each argument is. Python's type says what Python can express: an array, a sequence of
arrays, a class, `None`, a choice of strings. What it cannot (a shape, which axes are stacks, the space a thing
lives in) stands beside it, as a `Spec` in an `Annotated`. From the backend function that makes the dense tensor of
a tangent vector:

```python
def tv_to_dense(
        frame: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
        ],
        coordinates: Tuple[
            Annotated[Sequence[NDArray], Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
        ],
        left_boundary: Union[
            None, Literal['ones'], Annotated[NDArray, Spec(shape='(rL[0],) | C+(rL[0],) | K+C+(rL[0],)')]
        ] = 'ones',
        right_boundary: Union[
            None, Literal['ones'], Annotated[NDArray, Spec(shape='(rR[d],) | C+(rR[d],) | K+C+(rR[d],)')]
        ] = 'ones',
) -> Annotated[NDArray, Spec(shape='K+C+[(rL[0],)]+(N[0],...,N[d-1])+[(rR[d],)]')]:
    """Form the dense tensor represented by a frame-coordinates tangent vector. (...)"""
    s = match_types(tv_to_dense, locals())
```

`frame` is a tuple of four parts, `down`, `up`, `left` and `right`, each a sequence of `d` arrays; array `i` of
`down` has the frame's stack `C` and then two axes, of sizes `nD[i]` and `N[i]`. `coordinates` has the tangent
stack `K` in front of `C`. Each boundary is `None`, `'ones'`, or a vector of the bond size, with or without stacks.
The result is one array: `K+C`, then the left leg if `left_boundary` is `None`, the `d` modes, and the right leg
if `right_boundary` is `None`.

**The same letter is the same size**, across all the arguments of a call: `N[i]` of `down` is `N[i]` of `V`. The
first statement, `match_types(tv_to_dense, locals())`, checks every call against the annotations and refuses one
that does not fit, with a message that names the argument.

**On the API page**, the signature shows the Python types, and each parameter's description starts with its `Spec`,
written as `name: space, tags, body`: for `frame`, the four lines `down: len=d, elm_shape=C+(nD[i], N[i])` to
`right: ...`. Where a `Union` has several members with a `Spec`, each line says whose it is (`NDArray: shape=...`).

## The decode table

| You see | It means |
|---|---|
| `Spec(shape='K+C+(a, b)')` | one array: the axes of the blocks `K` and `C`, then two axes of sizes `a` and `b` |
| `Spec(len='d', elm_shape='C+(r[i], n[i], r[i+1])')` | `d` arrays, array `i` of that shape. With `Sequence[NDArray]` they are a tuple or a list (ragged); with `NDArray`, one array whose first axis is the `d` (uniform); with `RaggedOrUniform`, either |
| `Spec(value='(N[0],...,N[d-1])')` | integers, the sizes `N[0]` to `N[d-1]` |
| `Spec(len='d+1')` | a collection of `d+1` things, of which only the length is stated |
| `C`, `W`, `K`, `F` | **blocks** of zero or more axes: the frame stack, the probe stack, the tangent stack, the jet axes. The same letters as the suffixes of local variables (`mu_WCa`) and the strings of [`contract`](grouped_contractions.md). Legend: [Batching and stacking](batching_and_stacking.md) |
| `n[i]`, `r[i+1]`, `N[0]` | single axes, members of a family of sizes |
| `[(rL[0],)]` | an axis present only in some calls: here, where `left_boundary` is `None` ([Boundary legs](boundary_legs.md)) |
| `~W` | each axis of `W` has the block's size or 1 |
| `space='X'`, `space='P⊗V_i*'` | the space the thing lives in; `*` marks the dual, a covector |
| `tags='HOST bool'` | a host numpy array of booleans, never jax or traced: static structure, such as the masks of the uniform layer. No tag: any dtype, numpy or jax |
| `name='down'` | the name of a part; refusals use it (`frame.down[1]`) |
| a class, `other: 'TuckerTensorTrain'`, `-> 'TuckerTensorTrain'`, or `self` | an object of the class, whose fields state their types; it has the letters of the fields, so the same sizes as `self`, in a return as in a parameter |
| `Annotated['TuckerTensorTrain', Spec(name='tucker_cores', ...), Spec(name='tt_cores', ...)]` | an object of the class with letters of its own |
| `(n[i]+n_other[i], N[i])`, `(r[i]*r_other[i],)` | in a return, a size worked out from others: the ranks of a sum add, those of a product multiply |
| `# for numerical stability` | words about the argument, after the annotation |

The whole language: [Type patterns](type_patterns.md).

## Signatures with comments

Some modules have not yet moved to annotations. There the Python type stands alone, and the same text follows it in
a trailing `#` comment, the pattern as one string (`name: space, tags, body; note`). From
`t3toolbox.backend.sampling.probing`:

```python
def t3_probe(
        x:                 typ.Tuple,                    # the point: X, (tucker_cores, tt_cores), elm_shapes
                                                         #   C+(nDi,Ni), C+(ri,nDi,r(i+1))
        ww:                typ.Sequence[NDArray],        # input jets: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,)
        order:             typ.Tuple[int, ...] = (),     # the jet shape; F=tuple(n+1 for n in order)

        left_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (r0,) | C+(r0,) | W+C+(r0,)
        right_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (rd,) | C+(rd,) | W+C+(rd,)
) -> typ.Tuple[NDArray, ...]:               # z: P⊗V_i*, len=d, elm_shape=F+W+C+[(r0,)]+(Ni,)+[(rd,)]
```

Many comments write a family's member without brackets: `Ni`, `r0`, `r(i+1)` are `N[i]`, `r[0]`, `r[i+1]`.
The API page shows such a signature as it is in the source, comments included.
