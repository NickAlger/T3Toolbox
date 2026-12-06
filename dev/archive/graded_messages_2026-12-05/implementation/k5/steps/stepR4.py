"""K5 part R, step 4: the pages' definitional lines (k5/prose_edits.md §5; the narrative stays P19's and K7's).

- ``docs/uniform_equivalence_contract.md``: "The vector I/O boundary" section, its title, first paragraph, bullets,
  the end of "So the contract is not weakened", and "The fill must be finite".
- ``docs/naming_conventions.md``: the fitting line naming ``pack_sample`` and the packedness utilities.
- ``docs/glossary.md``: the entry "packed vectors" (and its link to the renamed section).

The pages are Markdown with plain backticks, no roles (none of the three uses one): the prose's ``:py:func:`` names are
written as backticked names here (build notes R-9).

    python3 -B stepR4.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])

UE = 'docs/uniform_equivalence_contract.md'
t = F[UE]
start = t.index('## The vector I/O boundary — packedness mirror')
end = t.index('**The padding convention is a prefix**')
t = t[:start] + '''## The vector I/O boundary — one form per layer

The sampling ops (`probe` / `apply` / `entries` and their derivatives) take mode-**vectors** across the
ragged/uniform seam, and `probe` returns them too. **The container is the form**: a tuple or a list of `d`
arrays is ragged, one array (its mode axis first, every mode zero-padded to the common width `N`) is packed.
The ragged layer takes the ragged form, the uniform layer the packed one, in the backend and in the frontend
(where the packed form is a `PackedVectors`, the array with its mode sizes); neither converts for its caller.

Here the contract holds *after unpacking*: `unpack(op_uniform(pack(v))) == op_ragged(v)`, equivalently
`op_uniform(pack(v)) == pack(op_ragged(v))`, up to zero coefficients on the jet axes of input jets whose jet
sizes differ by mode (the same polynomial).

So the contract is not weakened — it attaches to whichever form crossed the boundary. The packed form is
the **inner-loop path** (the optimizer keeps probe residuals packed end-to-end — no per-matvec
unpack/repack, and `d` stays a single scan-able axis rather than a Python list). A backend user packs once
with `packing.pack_vectors` / `pack_index` (the width `sampling_variables.frame_padded_width`) and unpacks a
probe result with `unpack_vectors`.

''' + t[end:]
t = sub(t, '''**The fill must be finite.** "Garbage don't-care" implicitly assumes finite garbage: masking works by
multiplication, and `0 × NaN = NaN` — padding filled with `NaN`/`inf` ("to be safe") poisons masked
reductions and breaks correctness. Zeros are the robust fill, and packed vectors always travel with
their shape information (the fill is never used to infer shape).
''', '''**What the padding may hold.** The sampling layer selects the padding of every input away
(`where(mask, x, 0)`), so there the padding of data may hold anything, `inf` and `nan` included; the rest of
the uniform library masks by a product, and `0 × NaN = NaN`, so the padding of a uniform tensor's cores must
be finite. Zeros are the robust fill, and every packed object the library returns has them; packed vectors
always travel with their shape information (the fill is never used to infer shape).
''', 'contract: the fill')
F[UE] = t

NC = 'docs/naming_conventions.md'
t = F[NC]
t = sub(t, '''  the `uniform_*_kind` seam builders, `pack_sample`/`pack_data`, and the packedness utilities
  (`is_packed`, `pack_if_ragged`) are fitting infrastructure, not family data ops.
''', '''  the `uniform_*_kind` seam builders, and `pack_batch` are fitting infrastructure, not family data ops; the
  packers and the form reader are `backend.packing`'s.
''', 'naming: fitting is role-named')
F[NC] = t

GL = 'docs/glossary.md'
t = F[GL]
t = sub(t, '''- **packed vectors** (`pack_vectors`, `unpack_vectors`, `pack_if_ragged`; also: packedness mirror). Mode vectors as one
  `(d,) + … + (N,)` zero-padded array instead of a length-`d` list; the uniform backend's functions return the form
  they were given, the uniform frontend takes and returns a `PackedVectors` (the array with its mode sizes).
  [The vector I/O boundary](uniform_equivalence_contract.md#the-vector-io-boundary--packedness-mirror)
''', '''- **packed vectors** (`backend.packing`; the frontend's `PackedVectors`). Mode vectors as one `(d,) + … + (N,)`
  zero-padded array instead of a length-`d` list. Each layer takes its own form; nothing converts for its caller:
  the uniform layer, backend and frontend, takes and returns the packed form (the frontend as a `PackedVectors`, the
  array with its mode sizes).
  [The vector I/O boundary](uniform_equivalence_contract.md#the-vector-io-boundary--one-form-per-layer)
''', 'glossary: packed vectors')
F[GL] = t
F.write()
