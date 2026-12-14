#!/usr/bin/env python3
"""Train the CoFA policy with the architecture used in the paper."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import jax
import numpy as np
import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents import cofa_agent
from utils.datasets import Dataset
from utils.datasets_loader import load_ft_history_dataset_dir, save_norm_stats
from utils.flax_utils import save_agent


def json_default(value):
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def make_cofa_config(args: argparse.Namespace):
    config = cofa_agent.get_config()
    config.update(
        dict(
            lr=args.lr,
            actor_encoder_lr=args.actor_encoder_lr,
            force_encoder_lr=args.force_encoder_lr,
            actor_head_lr=args.actor_head_lr,
            predictor_lr=args.predictor_lr,
            batch_size=args.batch_size,
            horizon_length=args.horizon,
            encoder=args.encoder,
            img_keys=tuple(args.img_keys),
            arm_type=args.arm_type,
            force_source="ft_history",
            force_history_length=args.force_history_length,
            force_encoder_type="gru",
            num_contact_phases=args.num_experts,
            predictive_force_loss_weight=0.0,
            phase_loss_weight=0.0,
            future_flow_gate_loss_weight=args.future_flow_loss_weight,
            use_predicted_force_embed_in_actor=False,
            use_phase_logits_in_actor=False,
            use_future_flow_gate_in_actor=True,
            use_phase_moe_in_actor=True,
            detach_predictor_future_flow_gate_from_actor=True,
            predictor_condition_on_time=True,
            predictor_aux_use_noisy_actions=True,
            predictor_warmup_t=args.predictor_warmup_t,
            predictor_timestep_conditioning_mode="mlp_adaln",
            predictor_use_cls_token=False,
            predictor_mlp_state_include_actor_features=True,
            predictor_mlp_condition_include_actor_features=False,
            progressive_future_flow_denoising=True,
            progressive_future_flow_actor_condition_mode="current",
            progressive_future_flow_scale_by_action_time=False,
            future_flow_gate_time_mode="independent",
            future_flow_inference_seed_scale=1.0,
            p_aug=args.p_aug,
            c_aug=args.c_aug,
            front_p_aug=args.front_p_aug,
            front_c_aug=args.front_c_aug,
            action_loss_mode=args.action_loss_mode,
            gripper_loss_weight=args.gripper_loss_weight,
        )
    )
    return config


def load_dataset(args: argparse.Namespace):
    dataset_dict, _, _, norm_stats = load_ft_history_dataset_dir(
        args.data_dir,
        num_workers=args.data_loader_workers,
        state_normalization=True,
        action_normalization=True,
        gripper_action_relabel=args.gripper_action_relabel,
        symlog_temp=args.symlog_temp,
        arm_type=args.arm_type,
        return_norm_stats=True,
        load_raw_images=True,
    )
    dataset = Dataset.create(**dataset_dict)
    dataset.force_source = "ft_history"
    return dataset, norm_stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, help="Converted HDF5 dataset directory.")
    parser.add_argument("--save-dir", required=True, help="Directory for checkpoints and config.json.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--save-start-step", type=int, default=10000)
    parser.add_argument("--save-interval", type=int, default=5000)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--data-loader-workers", type=int, default=0)
    parser.add_argument("--arm-type", default="both_third", choices=("right", "left", "dual", "both", "both_front", "both_third"))
    parser.add_argument("--img-keys", nargs="+", default=("image_wrist_right", "image_front"))
    parser.add_argument("--encoder", default="robotics_wrist_resnet18_imagenet")
    parser.add_argument("--force-history-length", type=int, default=1)
    parser.add_argument("--num-experts", type=int, default=2)
    parser.add_argument("--future-flow-loss-weight", type=float, default=0.5)
    parser.add_argument("--predictor-warmup-t", type=float, default=0.2)
    parser.add_argument("--p-aug", type=float, default=0.5)
    parser.add_argument("--c-aug", type=float, default=1.0)
    parser.add_argument("--front-p-aug", type=float, default=-0.5)
    parser.add_argument("--front-c-aug", type=float, default=-1.0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--actor-encoder-lr", type=float, default=1e-4)
    parser.add_argument("--force-encoder-lr", type=float, default=3e-4)
    parser.add_argument("--actor-head-lr", type=float, default=3e-4)
    parser.add_argument("--predictor-lr", type=float, default=3e-4)
    parser.add_argument("--action-loss-mode", default="all", choices=("all", "translation", "rotation", "gripper"))
    parser.add_argument("--gripper-loss-weight", type=float, default=0.0)
    parser.add_argument("--gripper-action-relabel", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--symlog-temp", type=float, default=10.0)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    save_dir = Path(args.save_dir).expanduser()
    save_dir.mkdir(parents=True, exist_ok=True)

    config = make_cofa_config(args)
    dataset, norm_stats = load_dataset(args)
    save_norm_stats(save_dir / "normalization.npz", norm_stats)

    def sample_batch():
        return dataset.sample_sequence_with_ft_history(
            config["batch_size"],
            sequence_length=args.horizon,
            discount=1.0,
            ft_history_length=config["force_history_length"],
            motion_history_length=config.get("motion_history_length"),
        )

    # Network initialization follows the original training entrypoint: it uses a
    # single transition action, while updates use horizon-length action chunks.
    example_batch = dataset.sample(())
    agent = cofa_agent.Flow_BC_Agent.create(
        args.seed,
        example_batch["observations"],
        example_batch["actions"],
        config,
    )

    config_payload = config.to_dict()
    config_payload["normalization_stats"] = "normalization.npz"
    config_payload["note"] = "CoFA main model. Future-F/T inference seed is Gaussian to match the paper algorithm."
    with (save_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(config_payload, f, indent=2, default=json_default)

    for step in tqdm.trange(1, args.steps + 1, desc="training"):
        agent, info = agent.update(sample_batch())
        if step % args.log_interval == 0:
            scalar_info = {k: float(np.asarray(v)) for k, v in info.items() if np.asarray(v).shape == ()}
            print(json.dumps({"step": step, **scalar_info}, sort_keys=True))
        if args.save_interval > 0 and step >= args.save_start_step and step % args.save_interval == 0:
            save_agent(agent, str(save_dir), step)

    if args.save_interval <= 0 or args.steps < args.save_start_step or args.steps % args.save_interval != 0:
        save_agent(agent, str(save_dir), args.steps)


if __name__ == "__main__":
    main()
