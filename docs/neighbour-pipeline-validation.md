# CUDA neighbour pipeline revalidation, 15 November 2026

The requested production optimisations already exist on
`phase/05-03-optimisation` at `a8bba43415de4016be35df526fa8ba96427f9085`.
The initially clean simulator tree already has a checked device neighbour prefix,
compact GPU histogram/scan/scatter and a sparse-domain sorted fallback. This work
adds larger scan qualification and missing benchmark attribution; production code,
physics, interfaces and CPU backends are unchanged.

The source paths and line numbers below refer to the recorded revisions.
See the [CUDA implementation guide](cuda.md#implementation-and-numerical-limits)
for the current native layout.

## Actual implementation and original costs

The historical host round trip is visible at
`87145510a9e5d812066138c35f1fac82e4f593b0:src/cuda/solver.rs:267–283`:
download all row lengths, call `prefix_offsets`, then upload the offsets.
That revision's `native/bridge.cpp:287–289` submits the global padded bitonic
network. Both descriptions are historical, rather than current bottlenecks.

The current path is:

- `src/cuda/solver.rs:399`: select the index, submit discovery and download only
  the terminal storage total before checked geometric neighbour reservation.
  `prefix_offsets` at line 223 is compiled only for tests.
- `native/state_observation.cuh:103`: scan the device array `[0,c0,c1,...]`,
  producing row offsets `[0,c0,c0+c1,...]`, including the terminal offset.
  Counts are bounded by `N-1`; the admitted `N <= 2^31` bounds the sum below
  `2^62`. Invalid counts retain ordered storage diagnostics. Correction scratch
  owns the block totals and is reused by later numerical work.
- `native/compact_grid.cuh`: clear counts, compute cell IDs and histogram, scan
  counts, initialise cursors, then scatter particle indices. Particle attributes
  remain in their original allocations. Cell offsets/counts use u32 bounded by N;
  neighbour offsets use u64. Persistent index storage grows within checked bounds.
- `src/cuda/solver.rs:137` and `native/bridge.cpp:283`: bound dense-grid admission
  by 16,777,216 cells and `max(4096,8*N)`, checking coordinates, dimensions and
  allocation sizes. Other domains use the existing tiled merge sort; operation 13
  is no longer the global bitonic network. Individual bitonic stages remain test
  controls.
- `native/neighbours.cuh` and `native/row_sort.cuh`: preserve the same cell-width,
  floor, support, self-exclusion and checked-distance rules. Mandatory identity
  row sorting removes atomic-scatter ordering from subsequent floating-point sums.

The Driver-only build emits PTX with nvcc and compiles the host bridge separately
with G++, loading driver symbols dynamically. The existing integer scan fits this
boundary without introducing CUB Runtime launchers or linking the CUDA Runtime.
There is no new compilation or dependency model in this revision.

`bridge.cpp:207–239` retains completion before CPU observations, storage access
with pending work and error recovery. Count/prefix completes before the host reads
the allocation total; fill/row-sort completes before diagnostics are accepted and
numerical work proceeds. Individual grid, scan and sort kernels depend on ordering
in the same private stream. This revision removes no production synchronisation.
The empty path retains its constant zero-offset initialisation. Cancellation,
transactional promotion, poisoning after uncertain completion and retryable
allocation failures retain their existing boundaries.

## Changes and verification method

`tests/unit/cuda/observation_tests.rs` adds a 4,194,307-row test at blocks 32, 64,
128 and 256. Alternating maximum/zero rows, all maximum rows and then all zero
rows check every offset against a closed-form integer oracle, the terminal
readback and scratch reuse. It exercises totals exceeding u32 without allocating
quadratic neighbour storage. Existing tests cover zero/tiny counts, scan block
tails, malformed counts, complete ordered neighbour rows, all 16,777,216 admitted
grid cells, sparse fallback, boundary/extreme coordinates and twelve accepted
steps with velocity effects. Mathematical maximum particle counts and physical
VRAM exhaustion are not executable resource tests.

`tests/native/compact_grid_bench.cpp` now reports separate key/histogram, grid
clear/prefix/scatter, spatial sort and neighbour-prefix event intervals. Another
untimed discovery intercepts actual driver copy, stream-wait and allocation calls;
the ordinary discovery wall timer remains uninstrumented. The Python collector
also validates diagnostic hashes, records the actual warm-up protocol and rejects
invalid sample counts before creating output.

## Measurement boundaries

Measurements use the primary PC, Ryzen 9 7900X and RTX 4070 (12,282 MiB), WSL2,
driver 610.88 (NVIDIA-SMI user version 610.57.01), CUDA 13.3.73, G++ 13.3.0,
Rust 1.96.0. Builds use locked offline release CUDA, compute_89,
`--fmad=false --ftz=false --prec-div=true --prec-sqrt=true -O3`.
An independent `git archive HEAD` export and Cargo target leave the PC checkout
and installed application untouched. Its production fingerprint is
`d9fcfcd08e0f9ab122ef664963ae751a2174e58bc9aa8b2ee980c44705e76662`.

Each final campaign has five alternating policy pairs at 65,536, 262,144,
1,048,576 and 4,194,304 particles, in normal, dense and sparse distributions.
Complete-step processes start new simulations with five accepted warm-up steps
and twelve timed steps, refinement four, eight iterations, radius 0.1 m, default
effects, no planes and block 128. Their final state and diagnostic hashes must
match exactly across policies and all pairs. Native static lattices use unit
radius/width and spacings 0.6/0.4/4.0; complete simulations use spacings
0.05/0.035/0.4 m. These are different experiments, with separately reported clocks.

The original native harness was run before edits. An early extended campaign
could overlap finishing integration checks; it and the exploratory complete-step
campaign are retained separately and excluded from the final comparison. Final
native and step campaigns execute serially after correctness and compilation,
followed by separate 20 ms whole-device memory sampling and sanitizer runs.

The current baseline already contains both requested optimisations. Forced sort
is the GPU-scan-only comparison; automatic admission is GPU scan plus binning.
No current matched legacy host-scan/bitonic measurement is claimed. The older EPQ
state-transfer assessment includes other fused observation changes, so its result
must not be presented as the isolated benefit of the prefix scan.

## Results

Complete accepted-step milliseconds. Each variant is the median of five process
medians (twelve steps each). Speedup is the median of the five paired ratios; it
can differ from the ratio of the displayed variant medians.

| Distribution | Particles | GPU scan + sort | GPU scan + grid/fallback | Paired speedup | Paired range |
| --- | ---: | ---: | ---: | ---: | ---: |
| normal | 65,536 | 3.971 | 3.552 | 1.118x | 1.111-1.127x |
| normal | 262,144 | 11.264 | 10.103 | 1.117x | 1.111-1.218x |
| normal | 1,048,576 | 42.580 | 37.302 | 1.139x | 1.129-1.147x |
| normal | 4,194,304 | 184.119 | 162.771 | 1.135x | 1.126-1.160x |
| dense | 65,536 | 4.895 | 4.696 | 1.106x | 1.019-1.111x |
| dense | 262,144 | 18.265 | 16.934 | 1.077x | 1.073-1.082x |
| dense | 1,048,576 | 80.607 | 74.442 | 1.082x | 1.077-1.088x |
| dense | 4,194,304 | 353.180 | 323.586 | 1.093x | 1.079-1.094x |
| sparse | 65,536 | 1.604 | 1.618 | 0.989x | 0.972-1.083x |
| sparse | 262,144 | 3.910 | 3.915 | 0.995x | 0.991-1.006x |
| sparse | 1,048,576 | 15.519 | 15.496 | 1.001x | 0.982-1.113x |
| sparse | 4,194,304 | 68.679 | 68.368 | 1.002x | 0.994-1.022x |

Every normal/dense paired median improves. Sparse results are mixed around parity,
as expected for two policies selecting the same fallback; no sparse acceleration
is claimed. All 120 final step observations match final-state and diagnostic
hashes within each workload. No formal significance or other-device claim follows.

At 4,194,304 **static normal** particles, separate native attribution gives:

| Stage | GPU scan + sort (ms) | GPU scan + grid (ms) |
| --- | ---: | ---: |
| Cell generation / fused IDs and histogram | 0.624 | 0.791 |
| Clear grid counts | 0.000 | 0.007 |
| Spatial sorting | 13.617 | 0.000 |
| Cell prefix and cursors | 0.000 | 0.032 |
| Index scatter | 0.000 | 0.249 |
| Complete index, separate interval | 14.221 | 1.081 |
| Neighbour count | 11.773 | 9.352 |
| Neighbour CSR and tile prefixes | 2.113 | 2.293 |
| Neighbour row fill | 23.816 | 23.200 |
| Identity row sort | 4.011 | 3.991 |
| Complete discovery, host wall clock | 57.591 | 41.115 |

Event stages come from separate warmed submissions, not a decomposition to add
into discovery wall time or an evolving timestep. The grid key interval includes
histogram atomics; the sorted key interval does not. Prefix work is unchanged in
production. All 120 final native records report zero uploads, one eight-byte
download, two explicit stream waits and zero allocations per warmed discovery.

Native normal index reservations fall from 268,435,456 to 45,456,304 bytes; total
explicit reservations fall from 987,875,408 to 764,896,256 bytes. The separate
complete-step memory campaign samples whole-device usage every 20 ms:

| Distribution, 4,194,304 particles | Sort sampled peak (MiB) | Grid/fallback sampled peak (MiB) |
| --- | ---: | ---: |
| normal | 2308 | 2108 |
| dense | 3276 | 3072 |
| sparse | 1822 | 1822 |

Every memory probe reports a 1,002 MiB pre-run whole-device baseline. These
sampled absolute peaks include unrelated/driver usage and can miss shorter
replacement transients; they are not exact per-process maxima. Memory-probe
timings are excluded from ordinary timings.

Fresh validation passed:

- CUDA library: 51 tests under each policy; public boundary/execution: 10 each.
- CPU/viewer ordinary suite: 392 passed, 25 explicitly ignored graphics/resource
  checks. These skips are not executed checks.
- Compute Sanitizer memcheck: three observation/prefix checks, including the large
  new scan, and six grid checks, including the full cell ceiling; zero errors.
- Racecheck: integer-prefix oracle and complete grid/CPU/sorted-row oracle; zero
  hazards or warnings. Synccheck: prefix oracle and six grid checks; zero errors.
- Native injected-driver tests with AddressSanitizer/UndefinedBehaviorSanitizer,
  strict release CUDA Clippy, Rust formatting and whitespace checks passed.

A broad CPU build **without viewer** still fails the pre-existing cache/viewer
CLI assertion in `tests/cache_workflow.rs:92`: it expects usage exit 2 and receives
the unavailable-viewer exit 3. The same failure was reproduced on the exported
unchanged production source. It is retained in both logs and is outside this
neighbour-pipeline change. The viewer-enabled ordinary suite passes.

**Retain the existing GPU prefix and compact grid.** The refreshed measurements
support faster normal/dense accepted steps, lower grid memory and exact tested
behaviour. This revision adds no production speedup; it closes attribution and
large-scan verification gaps in the existing implementation.

Remaining limits are short evolving runs, one GPU/toolchain, bounded grid admission,
and quadratic explicit-neighbour storage for concentrated distributions. No real
VRAM exhaustion, device loss or maximum theoretical particle allocation was induced.
The next neighbour-pipeline target is fill/traversal: the large native normal case
still spends 23.200 ms filling rows, versus 1.081 ms building the index. Profile
representative evolved states before adding caching or changing row storage; retain
the deterministic reduction order and independent neighbour oracles.

Raw observations, summaries, hashes and logs are retained in EPQ
`docs/project/development/assets/neighbour-pipeline-20261115/`.

## Reproduction

The build and collector commands in [compact-grid.md](compact-grid.md) apply.
Use `--sizes 65536 262144 1048576 4194304 --pairs 5` for native attribution;
add `--warmup 5 --steps 12` with the complete-step executable for step timings.
These commands start new simulations. Force the retained fallback using
`MAELSTROM_CUDA_SPATIAL_INDEX=sort` before process startup.

No commit, push, branch/tag change or parent gitlink advancement is part of this
work. Existing unrelated EPQ edits remain intact.
