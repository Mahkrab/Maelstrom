# CUDA host acceptance storage

The CUDA backend retains a complete synchronous host snapshot. `Simulation::snapshot`
and `Snapshot::particles` remain infallible borrows; cloning still creates an independent
checkpoint. Worker observations, headless clients, export and the viewer consume those
host particles. Rendering converts positions to camera-relative centres and reads
velocities for energy colours. The worker shares the immutable accepted snapshot with
the viewer. Snapshot publication and render packing stay outside solver step clocks.
Snapshot queries access host memory immediately.

The native context owns a pinned host allocation with adjacent position (`[f32; 3]`)
and velocity (`u32`) regions. The velocity region includes the four-word containment
trailer. The bridge queues both copies on the solver stream and waits once before Rust
borrows either region. Context destruction releases the staging allocation. Reusable
pageable vectors and synchronous downloads handle unavailable pinning or a request
larger than the first reservation.

A private `host_particles` vector holds the spare snapshot allocation. Packing reads
staging by reference, copies the existing identities and preserves float bits. After
packing, ownership moves into `CudaStepOutput`; Simulation runs the same ordered host
validation, containment fallback and last cancellation poll. Device promotion remains
before host replacement. Headless clients return the previous snapshot's vector
directly to the solver. The worker attempts to reclaim it after replacing the published
observation and releasing the observation lock. A reader that retained the previous
snapshot can continue using it unchanged.

At fixed particle count, a CUDA run alternates two particle vectors after warm-up as
long as readers release previous snapshots before recycling. A retained observation
may require a replacement spare. Pinned staging reserves exactly `24N + 16` bytes for
non-empty states. Reusable download helpers use checked vector arithmetic and retain
capacity on smaller requests. All transfer types are plain `Copy` types.

Allocation failure returns the existing HostAllocation error before commit. A transfer
failure may modify staging but cannot modify the current snapshot. Native uncertain-
completion poisoning, completion-error priority and resource lifetime are unchanged.
If validation/cancellation rejects a successfully materialised output, that private output
can be dropped and a retry may allocate a new spare. A shared publication allocates a
new snapshot header while a reader owns the previous one.

Build and test from this repository on a CUDA machine:

```sh
CUDA_HOME=/usr/local/cuda cargo clippy --locked --offline --features cuda --all-targets -- -D warnings
CUDA_HOME=/usr/local/cuda cargo test --locked --offline --features cuda --lib cuda:: -- --include-ignored --test-threads=1
CUDA_HOME=/usr/local/cuda cargo test --locked --offline --features cuda --test cuda_boundary --test cuda_execution -- --include-ignored
MAELSTROM_CUDA_SPATIAL_INDEX=sort CUDA_HOME=/usr/local/cuda cargo test --locked --offline --features cuda --lib cuda:: -- --include-ignored --test-threads=1
```

The focused host-storage checks are in native.rs and residency_tests.rs. The test-only
thread-local allocation hook fails a selected growing reservation without changing the
production allocator. Native Driver-injection tests continue to own transfer/completion,
poisoning, allocation recovery and failure-priority checks.

The EPQ `accepted-state-v1` evidence package records the original pageable-vector
reuse experiment. The Phase 5 transfer and rendering report records the pinned
readback and shared publication comparison. The complete-step benchmark example
starts a new simulation and hashes final state and diagnostic outcomes after timing.
