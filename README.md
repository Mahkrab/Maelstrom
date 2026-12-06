# Maelstrom

A 3D particle-fluid simulator with CPU and optional CUDA execution, live viewing,
and compiled image sequences you can play without computing the simulation again.

## Install

From this source checkout, install an optimised executable with viewing and compilation:

```sh
cargo install --path . --locked --features viewer
maelstrom doctor
```

For NVIDIA simulation, install with `--features viewer,cuda` instead. CUDA needs a
compatible toolkit at build time and driver/device at runtime. A CPU-only installation
uses no CUDA toolkit. See [installation and troubleshooting](docs/usage.md).

## Start here

```sh
maelstrom scenes list
maelstrom scenes create water --from builtin:falling-block-04
maelstrom view water --refine-timestep 4 --steps 480 --paused
```

Edit the new scene's `scene.toml`, `config.toml` and `render.toml` under the location printed by
`maelstrom paths`. Installed examples remain untouched. [Scenes and inputs](docs/inputs.md)
explains the geometry and numerical settings.

For two interacting blocks inside a box, create a copy with
`maelstrom scenes create collision --from builtin:two-blocks`. Its named initial groups share
one fluid model; the scene file supplies box bounds instead of hand-written planes.

## Compute once, watch later

```sh
maelstrom compile water --refine-timestep 4 --steps 480 --frame-stride 4
maelstrom runs list
maelstrom play <run-id>
```

`compile` runs the solver and renders images. `play` only reads those images: no
simulation, particle rendering or CUDA is needed. Copy the complete run directory
to another machine to watch it there. See [compiled runs and playback](docs/export.md).

For headless execution, use `maelstrom run water --steps 120`. It targets 1x simulated
time; `--unpaced` removes waiting. A slow solver reports lag rather than skipping work.
`view SCENE` starts a fresh live simulation; `rerun` recomputes recorded inputs from zero.
`view --cache DIRECTORY` opens saved particle motion without a solver.

To explore a cached simulation in 3D and export the chosen viewpoint:

```sh
# Starts a new simulation; subsequent commands use saved observations.
maelstrom cache bake water --steps 480 --frame-stride 4 -o water-cache
maelstrom view --cache water-cache --paused --camera-output chosen.toml
# Press S in the window to save the camera, then export without simulating again.
maelstrom video cache water-cache --render-config chosen.toml -o water.mp4
```

MP4 requires FFmpeg with libx264. `maelstrom video images <run-directory> -o water.mp4`
also converts existing validated PNG sequences without a cache. See the
[interactive cache and video guide](docs/video.md) for controls, camera portability,
frame timing, quality and cancellation.

## Choose the next guide

- [Commands, execution and measurement](docs/usage.md)
- [Scene library, geometry and configuration](docs/inputs.md)
- [Live viewer and controls](docs/viewer.md)
- [Compiled output, playback and saved-observation export](docs/export.md)
- [CUDA installation and numerical limits](docs/cuda.md)
- [Developer application API](docs/application.md)
- [Comparison fixtures and numerical verification](reference/README.md)

The executable's help lists commands and options without examples. Examples live in
these guides. Backend improvements do not establish physical accuracy or a particular
real-time particle capacity; measurements need a declared workload and environment.

## Source guide

The CLI in `src/cli/` resolves inputs before it calls the library.
`src/simulation/` owns accepted state and transactional timesteps. The CPU paths
use `src/fluid/`, `src/neighbours/` and a shared execution policy. The CUDA path
uses `src/cuda/` for launch orchestration and ownership of the native context.
Live viewing, export and playback consume accepted observations through the
application, cache and presentation modules.

```text
build_support/   Bundled inputs, build identity and optional CUDA compilation
native/abi/      Shared host and device record layouts
native/host/     CUDA driver loading and context resources
native/device/   Device kernels and numerical helpers
tests/           CLI and library tests, including stand-alone native checks
experiments/     Isolated solver and numerical research
```

Cargo builds the application and its optional PTX module. The
[native verification commands](docs/compact-grid.md#reproduction) build the
stand-alone native test and attribution tools with CMake and Ninja.
