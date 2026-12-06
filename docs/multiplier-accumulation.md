# Multiplier accumulation policies

`multiplier_accumulation` is a recorded numerical setting, independent of timestep
presets and particle storage layout. `ordered` is the default and preserves the
historical serial/CUDA reductions and saved comparison identities.

`neighbours_then_owner_v1` accumulates the squared substituted directions of all
active neighbours in ascending stable identity, then adds the squared owner
direction. Density, owner-gradient and correction reductions retain their original
order. Support filtering, signed constraints, kernels, regularisation, iteration
count and correction scale are unchanged. This reorders binary32 additions and can
change trajectories; it is an opt-in numerical variant, not an exact replacement.

This command starts a **new simulation** with the policy explicitly selected:

```sh
maelstrom run builtin:large-impact --backend cuda --numerical-mode experimental \
  --set 'multiplier_accumulation="neighbours_then_owner_v1"' \
  --steps 720 --unpaced --format json --output multiplier-run.json
```

The field also works in `[numerical]` configuration/scene overlays and on serial
and threaded CPU backends. Non-default values are included in canonical inspection,
configuration comparison identity and saved inputs. Recorded reruns reconstruct
the saved policy; absent historical fields mean `ordered`. An explicit `ordered`
override restores the original policy. No preset automatically selects the variant.

The CUDA implementation accumulates neighbour norms during the shared
density/owner-gradient traversal and omits the later higher-identity suffix. The
owner term follows that complete norm sum. The staged private results/publication
boundary remains: all geometry errors precede speculative numerical errors globally.
Density/constraint and reciprocal checks precede owner/gradient checks, followed by
norm and denominator checks. Within the norm calculation, the new policy's order
is neighbours then owner. No finite check, cancellation boundary or acceptance
validation is removed. Accepted buffers and Jacobi snapshots retain their ownership.

The private native setting occupies the previous trailing padding at byte 156;
the transfer structure remains 160 bytes. The bridge rejects unknown policy codes.
Scratch capacity and neighbour membership are unchanged. The API
`relaxed_multiplier` remains the historical reference; the explicitly named
`relaxed_multiplier_with_policy` and `PbfParameters` setter support the variant.

Tests retain a synthetic binary32 ordering counterexample and compare CUDA
intermediates against independently constructed CPU directions with current-support
changes. Spatial/identity multistep comparisons, both indices, all supported block
sizes, optional effects, staged error priority and cancellation/retry cover the
new policy. Primary-PC performance and trajectory-audit evidence belongs to the
EPQ milestone 05 implementation report; this guide makes no portability or
fluid-quality guarantee.
