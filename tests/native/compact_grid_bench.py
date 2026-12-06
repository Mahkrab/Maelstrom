#!/usr/bin/env python3
"""Collect alternating CUDA grid/sort comparisons in a new evidence directory.

Driver-only runs time one complete discovery after an untimed discovery; event
attribution and traffic counters come from separate work. With ``--steps``, each
process starts a new Simulation, completes accepted warm-up steps, then measures
the requested accepted steps. That mode requires exact final-state and diagnostic
hash agreement for every run of a distribution and particle count. Child stdout
and stderr, JSON samples, executable/PTX hashes and GPU details are retained.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("ptx", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sort-executable", type=Path, help="optional unmodified control executable for complete-step comparisons")
    parser.add_argument("--sizes", nargs="+", type=int, default=[65536, 262144, 1048576, 2097152, 4194304])
    parser.add_argument("--distributions", nargs="+", choices=["normal", "dense", "sparse"], default=["normal", "dense", "sparse"])
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1, help="accepted warm-up steps in complete-step mode")
    parser.add_argument("--steps", type=int, help="use the complete Simulation example executable and collect this many measured steps after --warmup accepted steps")
    args = parser.parse_args()
    if args.pairs <= 0 or args.warmup <= 0 or (args.steps is not None and args.steps <= 0):
        parser.error("pairs, warm-up steps and measured steps must be positive")
    if any(size <= 0 or size > 1 << 26 for size in args.sizes):
        parser.error("particle counts must be in 1..2^26")
    if args.sort_executable is not None and args.steps is None:
        parser.error("--sort-executable requires --steps")
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = {"host": platform.node(), "platform": platform.platform(), "pairs": args.pairs,
                "sizes": args.sizes, "distributions": args.distributions, "warmup_steps": args.warmup,
                "executable_sha256": hashlib.sha256(args.executable.read_bytes()).hexdigest(),
                "ptx_sha256": hashlib.sha256(args.ptx.read_bytes()).hexdigest(),
                "method": "one untimed discovery then one timed discovery and separate CUDA-event stages per process; traffic counters, when present, use another untimed discovery; alternating pairs"}
    if args.sort_executable is not None:
        metadata["sort_executable_sha256"] = hashlib.sha256(args.sort_executable.read_bytes()).hexdigest()
    if args.steps is not None:
        metadata["method"] = f"{args.warmup} untimed accepted steps then {args.steps} timed total-only Simulation steps; alternating policies; exact final-state and diagnostic hashes required"
    result = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"], capture_output=True, text=True, check=True)
    metadata["gpu"] = result.stdout
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    hashes = {}
    with (args.output / "samples.jsonl").open("w") as samples:
        for distribution in args.distributions:
            for size in args.sizes:
                for pair in range(args.pairs):
                    for policy in (["sort", "grid"] if pair % 2 == 0 else ["grid", "sort"]):
                        command = [str(args.executable.resolve()), str(args.ptx.resolve()), policy, str(size), distribution, "1"]
                        environment = os.environ.copy()
                        if args.steps is not None:
                            command = [str(args.executable.resolve()), str(size), distribution, str(args.steps)]
                            if policy == "sort" and args.sort_executable is not None:
                                command[0] = str(args.sort_executable.resolve())
                            # Select the policy in each fresh process; solver policy
                            # is read at construction and must not change within a run.
                            environment["MAELSTROM_CUDA_SPATIAL_INDEX"] = policy
                        if args.steps is not None and args.warmup != 1:
                            command.append(str(args.warmup))
                        result = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=180)
                        stem = f"{distribution}-{size}-{pair}-{policy}"
                        (args.output / f"{stem}.stdout").write_text(result.stdout)
                        (args.output / f"{stem}.stderr").write_text(result.stderr)
                        if result.returncode:
                            raise RuntimeError(f"{stem} exited {result.returncode}: {result.stderr}")
                        lines = result.stdout.splitlines()
                        if len(lines) != 1:
                            parser.exit(1, f"{stem}: expected one JSON sample, received {len(lines)}\n")
                        record = json.loads(lines[0])
                        record["pair"] = pair
                        if args.steps is not None:
                            key = (distribution, size)
                            observed = (record["accepted_state_sha256"], record["diagnostics_sha256"])
                            # Check each observation against the first trajectory.
                            expected = hashes.setdefault(key, observed)
                            if expected != observed:
                                raise RuntimeError(f"exact state or diagnostic mismatch: {stem}")
                        samples.write(json.dumps(record) + "\n")
                        samples.flush()
                print(f"completed {distribution}: {size}", flush=True)


if __name__ == "__main__":
    main()
