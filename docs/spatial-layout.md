# Spatial CUDA working state

CUDA's automatic particle layout groups working positions, neighbour tiles and
numerical owner lanes by the completed spatial index. It applies to admitted
compact grids at 32,000 particles and above. Smaller inputs and sparse sorted
fallback use identity storage. Force either path before creating a solver with
`MAELSTROM_CUDA_PARTICLE_LAYOUT=identity` or `spatial`; unset/`auto` selects the
automatic policy. Accepted snapshots, physical settings and replay identities do
not depend on this selector.

## Ownership and exact arithmetic

Prediction still starts from identity-ordered accepted vectors. Operation 33
builds slot-to-identity and identity-to-slot maps and gathers predicted positions
into slot 14. After successful completion, the bridge exchanges slots 2 and 14.
Both are private working allocations. Accepted position/velocity slots 0/1 are
untouched. Count/fill read the gathered cell-range positions directly; row offsets
and errors remain indexed by identity.

Spatial tiles group 32 physical owners. A parallel warp maximum forms tile
lengths before the checked integer tile prefix. Rows are sorted by stable member
identity as before. Operation 37 then replaces each identity with its physical
slot, retaining sequence, and records how many members precede the owner. This
lets density, multiplier, correction and projection use physical indices without
an inverse lookup on every neighbour. Density self insertion, lower-identity norm
prefix, owner norm and upper-identity suffix preserve the original additions and
checks. Physical error owners map back to the original ordinal before diagnostic
selection; public u64 identities remain owned by the unchanged host state.

Operation 34 scatters positions to identity order and exchanges the working
allocations back before velocity reconstruction/effects. Membership readers then
translate physical member slots to identities for the existing effects path.
Acceptance rejects a still-permuted working state. On cancellation or numerical
failure the accepted buffers survive; the next prediction overwrites all working
positions before rebuilding maps. Driver completion failures retain poisoning and
context-owned cleanup. Allocation exhaustion leaves the accepted state available.

Layout metadata in slot 15 contains three N-entry u32 arrays: permutation,
inverse and self insertion. Together with the extra position vector this costs
24N bytes; ragged-row padding can also change. Automatic fallback allocates no
layout scratch on first use. Previously allocated capacity can remain available
when bounds later select the identity path.

## Verification

Hardware tests compare every decoded member and insertion slot with an
independent all-pairs oracle, including empty rows, partial tiles and rows above
the cooperative-sort ceiling. Separate tests compare exact multi-step states,
enabled velocity effects and diagnostic bits at all supported block sizes and
both indices, then exercise cancellation and retry. Native fault injection checks
pointer ownership, phase rejection and failed completion. Tests retain private
module access through `#[path]`.

From the Maelstrom root on the selected CUDA machine:

```sh
CUDA_HOME=/usr/local/cuda cargo test --locked --offline --release --features cuda --lib cuda::solver::layout_tests:: -- --include-ignored --test-threads=1
```

The `scene_step_bench` example starts a new simulation, advances an explicit
evolution prefix and five warm-up steps, then times complete accepted steps.
Final state and diagnostic hashing occur outside those clocks. It does not
render or continue saved observations. The parent investigation records paired
performance, memory, sanitizers and the retention decision; this guide makes no
unqualified cross-device speedup claim.
