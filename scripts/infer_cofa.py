#!/usr/bin/env python3
"""Run offline CoFA inference from a checkpoint and a converted dataset.

This script performs policy inference on sampled observations from the HDF5
training/evaluation format. It is intentionally robot-agnostic; a real robot
client should provide the same observation dictionary fields.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents import cofa_agent
from utils.datasets import Dataset
from utils.datasets_loader import load_ft_history_dataset_dir, load_norm_stats
from utils.flax_utils import restore_agent_params_with_file


def load_saved_agent_config(checkpoint: Path):
    config = cofa_agent.get_config()
    candidates = [checkpoint.parent / "config.json", checkpoint.parent / "flags.json"]
    for path in candidates:
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        saved = payload.get("agent", payload)
        for key, value in saved.items():
            if value is not None and key in config:
                config[key] = value
        break
    return config


def force_algorithm_inference_defaults(config):
    config["future_flow_inference_seed_scale"] = 1.0
    return config


def resolve_norm_stats_path(checkpoint: Path, requested_path: str | None) -> Path:
    if requested_path:
        return Path(requested_path).expanduser()
    return checkpoint.parent / "normalization.npz"


def load_dataset(args: argparse.Namespace, norm_stats):
    dataset_dict, _, _ = load_ft_history_dataset_dir(
        args.data_dir,
        num_workers=args.data_loader_workers,
        state_normalization=True,
        action_normalization=True,
        gripper_action_relabel=args.gripper_action_relabel,
        symlog_temp=args.symlog_temp,
        arm_type=args.arm_type,
        norm_stats=norm_stats,
        load_raw_images=True,
    )
    dataset = Dataset.create(**dataset_dict)
    dataset.force_source = "ft_history"
    return dataset


def extract_active_action_chunk(padded_actions: np.ndarray, config, arm_type: str) -> np.ndarray:
    horizon = int(config["horizon_length"])
    if padded_actions.ndim != 2 or padded_actions.shape[1] % horizon != 0:
        raise ValueError(
            "Expected a flattened action chunk with shape (batch, horizon * action_dim)."
        )
    action_dim = padded_actions.shape[1] // horizon
    action_seq = padded_actions.reshape(padded_actions.shape[0], horizon, action_dim)
    if action_dim >= 14:
        if arm_type == "left":
            active_seq = action_seq[..., :7]
        elif arm_type in ("right", "both", "both_front", "both_third"):
            active_seq = action_seq[..., 7:14]
        else:
            active_seq = action_seq
    else:
        active_seq = action_seq
    return active_seq.reshape(padded_actions.shape[0], -1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Path to params_*.pkl.")
    parser.add_argument("--data-dir", required=True, help="Converted HDF5 dataset directory used to build observation shapes.")
    parser.add_argument("--normalization-stats", default=None, help="Optional path to training-set normalization.npz. Defaults to the checkpoint directory.")
    parser.add_argument("--output", default="cofa_inference_actions.npz", help="Output NPZ path.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--data-loader-workers", type=int, default=0)
    parser.add_argument("--arm-type", default="both_third", choices=("right", "left", "dual", "both", "both_front", "both_third"))
    parser.add_argument("--gripper-action-relabel", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--symlog-temp", type=float, default=10.0)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    checkpoint = Path(args.checkpoint).expanduser()
    config = force_algorithm_inference_defaults(load_saved_agent_config(checkpoint))
    config["horizon_length"] = int(config.get("horizon_length", args.horizon) or args.horizon)
    config["batch_size"] = args.num_samples
    config["force_source"] = "ft_history"

    norm_stats_path = resolve_norm_stats_path(checkpoint, args.normalization_stats)
    norm_stats = load_norm_stats(norm_stats_path)
    dataset = load_dataset(args, norm_stats)
    batch = dataset.sample_sequence_with_ft_history(
        args.num_samples,
        sequence_length=config["horizon_length"],
        discount=1.0,
        ft_history_length=int(config.get("force_history_length", 1) or 1),
        motion_history_length=config.get("motion_history_length"),
    )

    # Initialize with a single-transition action example; the sampled sequence
    # batch below is only used as an inference observation batch.
    init_batch = dataset.sample(())
    agent = cofa_agent.Flow_BC_Agent.create(
        args.seed,
        init_batch["observations"],
        init_batch["actions"],
        config,
    )
    agent = restore_agent_params_with_file(agent, str(checkpoint))
    padded_actions = np.asarray(
        agent.sample_actions(batch["observations"], rng=jax.random.PRNGKey(args.seed))
    )
    active_actions = extract_active_action_chunk(padded_actions, config, args.arm_type)

    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, actions=active_actions, padded_actions=padded_actions)
    print(f"saved actions: {output}")
    print(f"actions shape: {active_actions.shape}")
    print(f"padded_actions shape: {padded_actions.shape}")
    print(f"normalization_stats: {norm_stats_path}")
    print("future_flow_initialization: gaussian")


if __name__ == "__main__":
    main()
