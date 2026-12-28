"""Train the shuffled-prefix, blockwise-tail arm using the original optimizer and evaluation loop."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .persistence_noise import MATCHED_TAIL
from .persistence_protocol import (
    digest, file_hash, frozen_config, immutable_json, protocol, source_hash, validate_endpoint,
)


def matched_tail_protocol(smoke: bool = False) -> dict[str, Any]:
    original = protocol()
    spec = {key: value for key, value in original.items() if key not in {
        "specialization_margin", "ordering_margin", "mc_multiplier", "selection", "pilot_seed",
    }}
    spec.update(study="matched-tail-v1", parent_protocol_sha256=digest(original), smoke=smoke,
                conditions=[MATCHED_TAIL], max_training_runs=3, boundary_epochs=[],
                curve_epochs=sorted([*original["curve_epochs"], 90, 91, 95, 99]),
                tail_epochs=10, prefix_permutation_seed_base=300_000)
    if smoke:
        # Two prefix blocks followed by the shared final block; a single optimizer step per epoch.
        spec.update(epochs=30, train_images=8, test_images=8, development_images=4, batch_size=8,
                    pool_size=4, image_shape=[1, 8, 8], curve_epochs=[1, 20, 21, 30],
                    timestep_epochs=[30], timesteps=[0, 3])
    return spec


def matched_tail_config(seed: int, data_dir: str, device: str = "cuda", *, smoke: bool = False) -> dict[str, Any]:
    if seed not in (1, 2, 3):
        raise ValueError("Matched-tail confirmation uses seeds 1, 2 and 3")
    spec = matched_tail_protocol(smoke)
    config = frozen_config(spec, "refresh_10", seed, data_dir, device)
    config["run_name"] = f"persistence_{MATCHED_TAIL}_seed{seed}"
    config["persistence"]["condition"] = MATCHED_TAIL
    config["noise"]["schedule"] = MATCHED_TAIL
    if smoke:
        config["model"].update(base_channels=8, channel_mults=[1], time_emb_dim=16)
        config["diffusion"].update(num_timesteps=4)
    return config


def run(config: dict[str, Any], run_dir: Path, *, resume: bool = False) -> None:
    from .persistence_study import exclusive_lock
    from .persistence_train import train_run

    spec = config["persistence"]["protocol"]
    with exclusive_lock(run_dir.parent / f".{run_dir.name}.lock"):
        manifest_path = run_dir / "manifest.json"
        endpoint_path = run_dir / "endpoint.json"
        if (run_dir / "failure.json").exists():
            raise RuntimeError(f"Recorded failure in {run_dir}")
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest["config"] != config or manifest["environment"]["source_sha256"] != source_hash():
                raise ValueError("Existing manifest belongs to a different configuration or source")
        elif resume or endpoint_path.exists():
            raise ValueError("Cannot recover an output directory without its training manifest")
        if endpoint_path.exists():
            result = json.loads(endpoint_path.read_text(encoding="utf-8"))
            if result["manifest_sha256"] != digest(manifest) or result["evaluation_sha256"] != file_hash(run_dir / "evaluation.csv"):
                raise ValueError("Completed endpoint does not match the manifest or evaluation")
        else:
            if run_dir.exists() and any(run_dir.iterdir()) and not resume:
                raise FileExistsError(f"Run already exists: {run_dir}")
            try:
                result = train_run(config, run_dir, resume=resume)
            except Exception as exc:
                immutable_json(run_dir / "failure.json", {"type": type(exc).__name__, "message": str(exc)})
                raise
        validate_endpoint(result, spec, MATCHED_TAIL, config["seed"])
        immutable_json(run_dir / "endpoint.sha256.json", {"sha256": file_hash(endpoint_path)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, choices=[1, 2, 3], type=int)
    parser.add_argument("--data-dir", help="Directory containing the existing CIFAR-10 data")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Run the small synthetic GPU check")
    args = parser.parse_args()
    if not args.smoke and args.data_dir is None:
        parser.error("--data-dir is required for CIFAR-10 training")
    config = matched_tail_config(args.seed, args.data_dir or "unused", smoke=args.smoke)
    run(config, args.run_dir.resolve(), resume=args.resume)


if __name__ == "__main__":
    main()
