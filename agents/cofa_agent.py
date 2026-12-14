import copy
from typing import Any

import flax
import jax
import jax.numpy as jnp
import jax.tree_util
import ml_collections
import optax

from utils.encoders import encoder_modules
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.jax_aug import maybe_random_crop_batch, _color_jitter_maybe_stacked
from utils.networks import (
    ForceEncoder,
    ForceEncoderBetterPooling,
    FutureForcePhasePredictor,
    HierarchicalFTEncoderAttentionPooling,
    HierarchicalFTEncoderLastHidden,
    PredictivePhaseGatedAdaLNActorVectorField,
    TemporalGRUEncoder,
    TemporalGRULastEncoder,
    TemporalMLPEncoder,
    TemporalTCNEncoder,
)


def _resolve_force_arm(config):
    force_arm = config.get("force_condition_arm", "auto")
    if force_arm == "auto":
        return "left" if config.get("arm_type") == "left" else "right"
    return force_arm


def _resolve_motion_arm(config):
    motion_arm = config.get("motion_condition_arm", "auto")
    if motion_arm == "auto":
        return "left" if config.get("arm_type") == "left" else "right"
    return motion_arm


def _resolve_gripper_arm(config):
    gripper_arm = config.get("gripper_loss_arm", "auto")
    if gripper_arm == "auto":
        return "left" if config.get("arm_type") == "left" else "right"
    return gripper_arm


def _get_force_state_slices(force_arm):
    if force_arm == "left":
        return ((1, 4), (10, 13))
    return ((20, 23), (29, 32))


def _get_motion_state_slices(motion_arm, motion_state_mode="pose"):
    if motion_arm == "left":
        pose_slice = (4, 10)
        vel_slice = (13, 19)
    else:
        pose_slice = (23, 29)
        vel_slice = (32, 38)

    if motion_state_mode == "pose":
        return (pose_slice,)
    if motion_state_mode == "pose_vel":
        return (pose_slice, vel_slice)
    raise ValueError(
        f"Unknown motion_state_mode '{motion_state_mode}'. Expected one of ('pose', 'pose_vel')."
    )


def _get_motion_action_slice(motion_arm, action_dim):
    if action_dim >= 13:
        return (0, 6) if motion_arm == "left" else (7, 13)
    if action_dim >= 6:
        return (0, 6)
    raise ValueError(
        f"Could not resolve motion action slice from action_dim={action_dim}. "
        "Expected an action dimension of at least 6."
    )


def _get_gripper_action_indices(gripper_arm, action_dim):
    if action_dim >= 14:
        if gripper_arm == "both":
            return (6, 13)
        return (6,) if gripper_arm == "left" else (13,)
    if action_dim >= 7:
        return (6,)
    raise ValueError(
        f"Could not resolve gripper action index from action_dim={action_dim}. "
        "Expected an action dimension of at least 7."
    )


def _bounded_inverse_feature(values, tau):
    tau = max(float(tau), 1e-6)
    values = jnp.maximum(jnp.asarray(values), 0.0)
    return 1.0 / (1.0 + values / tau)


def _positive_symlog(values, scale):
    scale = max(float(scale), 1e-6)
    values = jnp.maximum(jnp.asarray(values), 0.0)
    return jnp.log1p(values / scale)


def _build_temporal_encoder(config, encoder_type, latent_dim):
    encoder_type = str(encoder_type)
    cnn_features = tuple(config.get("temporal_cnn_features", (64, 128, 128)))
    tcn_features = tuple(config.get("temporal_tcn_features", cnn_features))
    tcn_dilations = tuple(config.get("temporal_tcn_dilations", (1, 2, 4)))
    tcn_kernel_size = int(config.get("temporal_tcn_kernel_size", 3))
    gru_hidden_dim = int(config.get("temporal_gru_hidden_dim", max(int(latent_dim), 128)))
    mlp_hidden_dims = tuple(config.get("temporal_mlp_hidden_dims", (256, 256)))
    hier_sample_mlp_dims = tuple(config.get("temporal_hier_sample_mlp_dims", (64, 64)))
    hier_intra_hidden_dim = int(config.get("temporal_hier_intra_gru_hidden_dim", 64))
    hier_inter_hidden_dim = int(
        config.get("temporal_hier_inter_gru_hidden_dim", max(int(latent_dim), 128))
    )
    hier_attention_hidden_dim = int(
        config.get("temporal_hier_attention_hidden_dim", hier_inter_hidden_dim)
    )

    if encoder_type == "cnn":
        return ForceEncoder(latent_dim=latent_dim, cnn_features=cnn_features)
    if encoder_type == "cnn_better_pool":
        return ForceEncoderBetterPooling(latent_dim=latent_dim, cnn_features=cnn_features)
    if encoder_type == "tcn":
        return TemporalTCNEncoder(
            latent_dim=latent_dim,
            tcn_features=tcn_features,
            dilations=tcn_dilations,
            kernel_size=tcn_kernel_size,
        )
    if encoder_type == "gru":
        return TemporalGRUEncoder(latent_dim=latent_dim, hidden_dim=gru_hidden_dim)
    if encoder_type in ("gru_last", "last_gru"):
        return TemporalGRULastEncoder(latent_dim=latent_dim, hidden_dim=gru_hidden_dim)
    if encoder_type == "mlp":
        return TemporalMLPEncoder(latent_dim=latent_dim, hidden_dims=mlp_hidden_dims)
    if encoder_type in ("hier_gru_last", "hier_last"):
        return HierarchicalFTEncoderLastHidden(
            latent_dim=latent_dim,
            sample_mlp_dims=hier_sample_mlp_dims,
            intra_hidden_dim=hier_intra_hidden_dim,
            inter_hidden_dim=hier_inter_hidden_dim,
            attention_hidden_dim=hier_attention_hidden_dim,
        )
    if encoder_type in ("hier_gru_attn", "hier_attn"):
        return HierarchicalFTEncoderAttentionPooling(
            latent_dim=latent_dim,
            sample_mlp_dims=hier_sample_mlp_dims,
            intra_hidden_dim=hier_intra_hidden_dim,
            inter_hidden_dim=hier_inter_hidden_dim,
            attention_hidden_dim=hier_attention_hidden_dim,
        )
    raise ValueError(
        f"Unknown temporal encoder_type '{encoder_type}'. "
        "Expected one of ('cnn', 'cnn_better_pool', 'tcn', 'gru', 'mlp', "
        "'hier_gru_last', 'hier_gru_attn')."
    )


def _mask_force_in_observations(observations, state_slices, mask_ft_in_state):
    if not mask_ft_in_state or not hasattr(observations, "keys") or "state" not in observations:
        return observations

    masked_state = jnp.asarray(observations["state"])
    for start, end in state_slices:
        if masked_state.shape[-1] >= end:
            masked_state = masked_state.at[..., start:end].set(0.0)

    updated = dict(observations)
    updated["state"] = masked_state
    return updated


def _drop_observation_value(value, rng, drop_rate):
    drop_rate = float(drop_rate)
    if drop_rate <= 0.0:
        return value

    value = jnp.asarray(value)
    if drop_rate >= 1.0:
        return jnp.zeros_like(value)

    mask_shape = (value.shape[0],) + (1,) * (value.ndim - 1)
    keep = jax.random.bernoulli(rng, 1.0 - drop_rate, mask_shape)
    return value * keep.astype(value.dtype)


def _apply_actor_modality_dropout(batch, rng, state_drop_rate, non_front_image_drop_rate, img_keys):
    state_drop_rate = float(state_drop_rate)
    non_front_image_drop_rate = float(non_front_image_drop_rate)
    if state_drop_rate <= 0.0 and non_front_image_drop_rate <= 0.0:
        return batch
    if not hasattr(batch, "keys") or "observations" not in batch:
        return batch

    observations = batch["observations"]
    if not hasattr(observations, "keys"):
        return batch

    img_keys_tuple = (img_keys,) if isinstance(img_keys, str) else tuple(img_keys)
    drop_items = []
    if state_drop_rate > 0.0 and "state" in observations:
        drop_items.append(("state", state_drop_rate))
    if non_front_image_drop_rate > 0.0:
        for key in img_keys_tuple:
            if key != "image_front" and key in observations:
                drop_items.append((key, non_front_image_drop_rate))

    if not drop_items:
        return batch

    dropout_rngs = jax.random.split(rng, len(drop_items))
    updated_observations = dict(observations)
    for (key, drop_rate), key_rng in zip(drop_items, dropout_rngs):
        updated_observations[key] = _drop_observation_value(
            updated_observations[key],
            key_rng,
            drop_rate,
        )

    updated_batch = dict(batch)
    updated_batch["observations"] = updated_observations
    return updated_batch


def _roi_dim(value, limit):
    value = float(value)
    if value <= 0.0:
        return limit
    if value <= 1.0:
        return max(1, min(limit, int(round(value * limit))))
    return max(1, min(limit, int(round(value))))


def _roi_start(value, limit, crop_size):
    value = float(value)
    if value < 0.0:
        value = 0.0
    start = int(round(value * limit)) if value <= 1.0 else int(round(value))
    return max(0, min(start, limit - crop_size))


def _crop_resize_image_4d(image, top, left, height, width):
    image = jnp.asarray(image)
    img_h, img_w = image.shape[-3], image.shape[-2]
    crop_h = _roi_dim(height, img_h)
    crop_w = _roi_dim(width, img_w)
    top_px = _roi_start(top, img_h, crop_h)
    left_px = _roi_start(left, img_w, crop_w)
    cropped = image[:, top_px : top_px + crop_h, left_px : left_px + crop_w, :]
    if crop_h == img_h and crop_w == img_w:
        return cropped
    return jax.image.resize(cropped, image.shape, method="bilinear")


def _crop_resize_image(value, top, left, height, width):
    value = jnp.asarray(value)
    if value.ndim == 4:
        return _crop_resize_image_4d(value, top, left, height, width)
    if value.ndim == 5:
        batch_size, time_steps = value.shape[:2]
        flat = jnp.reshape(value, (batch_size * time_steps, *value.shape[-3:]))
        cropped = _crop_resize_image_4d(flat, top, left, height, width)
        return jnp.reshape(cropped, value.shape)
    return value


def _apply_actor_front_roi_crop(observations, config):
    if not bool(config.get("actor_front_roi_crop", False)):
        return observations
    if not hasattr(observations, "keys") or "image_front" not in observations:
        return observations

    updated = dict(observations)
    updated["image_front"] = _crop_resize_image(
        updated["image_front"],
        config.get("actor_front_roi_top", 0.05),
        config.get("actor_front_roi_left", 0.05),
        config.get("actor_front_roi_height", 0.90),
        config.get("actor_front_roi_width", 0.90),
    )
    return updated


def _apply_actor_state_mask(observations, mask_state):
    if not mask_state or not hasattr(observations, "keys") or "state" not in observations:
        return observations
    updated = dict(observations)
    updated["state"] = jnp.zeros_like(jnp.asarray(updated["state"]))
    return updated


def _build_dummy_force_history(ex_actions, force_history_length, force_input_dim):
    batch_shape = ex_actions.shape[:-1]
    return jnp.zeros((*batch_shape, force_history_length, force_input_dim), dtype=jnp.float32)


def _build_dummy_motion_history(ex_actions, motion_history_length, motion_input_dim):
    batch_shape = ex_actions.shape[:-1]
    return jnp.zeros((*batch_shape, motion_history_length, motion_input_dim), dtype=jnp.float32)


class Flow_BC_Agent(flax.struct.PyTreeNode):

    rng: Any
    network: Any
    config: Any = nonpytree_field()

    def _force_state_slices(self):
        return _get_force_state_slices(_resolve_force_arm(self.config))

    def _motion_state_slices(self):
        return _get_motion_state_slices(
            _resolve_motion_arm(self.config),
            str(self.config.get("motion_state_mode", "pose")),
        )

    def _use_motion_history_conditioning(self):
        return bool(self.config.get("use_motion_history_conditioning", False))

    def _motion_feature_type(self):
        return str(self.config.get("motion_feature_type", "raw_delta"))

    def _num_contact_phases(self):
        return int(self.config.get("num_contact_phases", 3))

    def _phase_label_names(self):
        num_phases = self._num_contact_phases()
        if num_phases == 2:
            return ("free", "nonfree")
        if num_phases == 3:
            return ("free", "transition", "contact")
        return tuple(f"class_{idx}" for idx in range(num_phases))

    def _finalize_phase_targets(self, phase_targets):
        phase_targets = jnp.asarray(phase_targets, dtype=jnp.int32)
        if self._num_contact_phases() == 2:
            return (phase_targets > 0).astype(jnp.int32)
        return phase_targets

    def _actor_observations(self, observations):
        actor_observations = _mask_force_in_observations(
            observations,
            self._force_state_slices(),
            bool(self.config.get("mask_ft_in_state_for_actor", True)),
        )
        actor_observations = _apply_actor_front_roi_crop(actor_observations, self.config)
        actor_observations = _apply_actor_state_mask(
            actor_observations,
            bool(self.config.get("mask_state_in_actor", False)),
        )
        return actor_observations

    def _fallback_force_history(self, observations):
        if not hasattr(observations, "keys") or "state" not in observations:
            raise KeyError("Predictive contact conditioning requires observation dicts with a 'state' key.")

        state = observations["state"]
        ft_chunks = []
        for start, end in self._force_state_slices():
            if state.shape[-1] >= end:
                ft_chunks.append(state[..., start:end])

        if not ft_chunks:
            raise ValueError(
                f"Could not recover FT channels from state with shape {state.shape} "
                f"using slices {self._force_state_slices()}."
            )

        current_ft = jnp.concatenate(ft_chunks, axis=-1)
        current_ft = jnp.expand_dims(current_ft, axis=-2)
        history_length = int(self.config.get("force_history_length", self.config["horizon_length"]))
        return jnp.repeat(current_ft, history_length, axis=-2)

    def _force_history(self, observations):
        if hasattr(observations, "keys"):
            if "force_history" in observations:
                return observations["force_history"]
            if "ft_history" in observations:
                return observations["ft_history"]
        return self._fallback_force_history(observations)

    def _select_motion_history_channels(self, delta_state_history):
        delta_state_history = jnp.asarray(delta_state_history)
        motion_chunks = []
        for start, end in self._motion_state_slices():
            if delta_state_history.shape[-1] >= end:
                motion_chunks.append(delta_state_history[..., start:end])

        if motion_chunks:
            return jnp.concatenate(motion_chunks, axis=-1)

        expected_dim = int(self.config.get("motion_input_dim", delta_state_history.shape[-1]))
        if delta_state_history.shape[-1] == expected_dim:
            return delta_state_history

        raise ValueError(
            f"Could not recover motion channels from delta_state_history with shape {delta_state_history.shape} "
            f"using slices {self._motion_state_slices()}."
        )

    def _fallback_delta_state_history(self, observations):
        if not hasattr(observations, "keys") or "state" not in observations:
            raise KeyError("Motion history conditioning requires observation dicts with a 'state' key.")

        state = jnp.asarray(observations["state"])
        history_length = int(
            self.config.get(
                "motion_history_length",
                self.config.get("force_history_length", self.config["horizon_length"]),
            )
        )
        motion_input_dim = int(self.config.get("motion_input_dim", 6))
        return jnp.zeros(
            (*state.shape[:-1], history_length, motion_input_dim),
            dtype=state.dtype,
        )

    def _fallback_motion_action_history(self, observations):
        if not hasattr(observations, "keys") or "state" not in observations:
            raise KeyError("Motion history conditioning requires observation dicts with a 'state' key.")

        state = jnp.asarray(observations["state"])
        history_length = int(
            self.config.get(
                "motion_history_length",
                self.config.get("force_history_length", self.config["horizon_length"]),
            )
        )
        action_dim = int(self.config.get("action_dim", 6))
        return jnp.zeros(
            (*state.shape[:-1], history_length, action_dim),
            dtype=state.dtype,
        )

    def _delta_state_history(self, observations):
        if not self._use_motion_history_conditioning():
            return None

        if hasattr(observations, "keys") and "delta_state_history" in observations:
            return self._select_motion_history_channels(observations["delta_state_history"])

        return self._fallback_delta_state_history(observations)

    def _select_motion_action_channels(self, action_history):
        action_history = jnp.asarray(action_history)
        start, end = _get_motion_action_slice(
            _resolve_motion_arm(self.config),
            int(action_history.shape[-1]),
        )
        return action_history[..., start:end]

    def _motion_action_history(self, observations):
        if not self._use_motion_history_conditioning():
            return None

        if hasattr(observations, "keys") and "motion_action_history" in observations:
            return self._select_motion_action_channels(observations["motion_action_history"])

        return self._select_motion_action_channels(self._fallback_motion_action_history(observations))

    def _action_tensor(self, flat_actions):
        flat_actions = jnp.asarray(flat_actions)
        if self.config["action_chunking"]:
            return jnp.reshape(
                flat_actions,
                (flat_actions.shape[0], self.config["horizon_length"], self.config["action_dim"]),
            )
        return flat_actions[:, None, :]

    def _gripper_action_indices(self, action_dim):
        return _get_gripper_action_indices(
            _resolve_gripper_arm(self.config),
            int(action_dim),
        )

    def _select_gripper_action_channels(self, action_tensor):
        indices = jnp.asarray(
            self._gripper_action_indices(action_tensor.shape[-1]),
            dtype=jnp.int32,
        )
        return jnp.take(jnp.asarray(action_tensor), indices, axis=-1)

    def _build_action_conditioned_motion_history(self, delta_state_history, action_history):
        delta_state_history = jnp.asarray(delta_state_history)
        action_history = jnp.asarray(action_history)
        if delta_state_history.shape[-1] < 6 or action_history.shape[-1] < 6:
            raise ValueError(
                "action_conditioned motion features require 6D pose deltas and 6D arm actions."
            )

        delta_pose = delta_state_history[..., :6]
        delta_pos = delta_pose[..., :3]
        delta_rot = delta_pose[..., 3:6]
        cmd_pos = action_history[..., :3]
        cmd_rot = action_history[..., 3:6]

        eps = float(self.config.get("motion_action_eps", 1e-3))
        active_threshold = float(self.config.get("motion_action_threshold", 1e-2))

        cmd_pos_norm = jnp.linalg.norm(cmd_pos, axis=-1, keepdims=True)
        cmd_rot_norm = jnp.linalg.norm(cmd_rot, axis=-1, keepdims=True)
        pos_active = (cmd_pos_norm > active_threshold).astype(delta_pose.dtype)
        rot_active = (cmd_rot_norm > active_threshold).astype(delta_pose.dtype)

        pos_unit = cmd_pos / jnp.maximum(cmd_pos_norm, eps)
        rot_unit = cmd_rot / jnp.maximum(cmd_rot_norm, eps)

        pos_proj = jnp.sum(delta_pos * pos_unit, axis=-1, keepdims=True)
        rot_proj = jnp.sum(delta_rot * rot_unit, axis=-1, keepdims=True)

        pos_orth = delta_pos - pos_proj * pos_unit
        rot_orth = delta_rot - rot_proj * rot_unit

        delta_pos_norm = jnp.linalg.norm(delta_pos, axis=-1, keepdims=True)
        delta_rot_norm = jnp.linalg.norm(delta_rot, axis=-1, keepdims=True)

        pos_alignment = jnp.sum(delta_pos * cmd_pos, axis=-1, keepdims=True) / (
            jnp.maximum(delta_pos_norm * cmd_pos_norm, eps)
        )
        rot_alignment = jnp.sum(delta_rot * cmd_rot, axis=-1, keepdims=True) / (
            jnp.maximum(delta_rot_norm * cmd_rot_norm, eps)
        )

        pos_progress_ratio = jnp.tanh(pos_proj / jnp.maximum(cmd_pos_norm, eps))
        pos_residual_ratio = jnp.tanh(
            jnp.linalg.norm(pos_orth, axis=-1, keepdims=True) / jnp.maximum(cmd_pos_norm, eps)
        )
        rot_progress_ratio = jnp.tanh(rot_proj / jnp.maximum(cmd_rot_norm, eps))
        rot_residual_ratio = jnp.tanh(
            jnp.linalg.norm(rot_orth, axis=-1, keepdims=True) / jnp.maximum(cmd_rot_norm, eps)
        )

        return jnp.concatenate(
            [
                pos_active * pos_progress_ratio,
                pos_active * pos_residual_ratio,
                pos_active * jnp.clip(pos_alignment, -1.0, 1.0),
                rot_active * rot_progress_ratio,
                rot_active * rot_residual_ratio,
                rot_active * jnp.clip(rot_alignment, -1.0, 1.0),
            ],
            axis=-1,
        )

    def _build_action_conditioned_smallness_motion_history(self, delta_state_history, action_history):
        delta_state_history = jnp.asarray(delta_state_history)
        action_history = jnp.asarray(action_history)
        if delta_state_history.shape[-1] < 6 or action_history.shape[-1] < 6:
            raise ValueError(
                "action_conditioned_smallness motion features require 6D pose deltas and 6D arm actions."
            )

        delta_pose = delta_state_history[..., :6]
        delta_pos = delta_pose[..., :3]
        delta_rot = delta_pose[..., 3:6]
        cmd_pos = action_history[..., :3]
        cmd_rot = action_history[..., 3:6]

        eps = float(self.config.get("motion_action_eps", 1e-3))
        active_threshold = float(self.config.get("motion_action_threshold", 1e-2))
        smallness_tau = float(self.config.get("motion_smallness_tau", 0.25))
        magnitude_scale = float(self.config.get("motion_magnitude_scale", 1.0))

        cmd_pos_norm = jnp.linalg.norm(cmd_pos, axis=-1, keepdims=True)
        cmd_rot_norm = jnp.linalg.norm(cmd_rot, axis=-1, keepdims=True)
        pos_active = (cmd_pos_norm > active_threshold).astype(delta_pose.dtype)
        rot_active = (cmd_rot_norm > active_threshold).astype(delta_pose.dtype)

        pos_unit = cmd_pos / jnp.maximum(cmd_pos_norm, eps)
        rot_unit = cmd_rot / jnp.maximum(cmd_rot_norm, eps)

        pos_proj = jnp.sum(delta_pos * pos_unit, axis=-1, keepdims=True)
        rot_proj = jnp.sum(delta_rot * rot_unit, axis=-1, keepdims=True)

        pos_orth = delta_pos - pos_proj * pos_unit
        rot_orth = delta_rot - rot_proj * rot_unit

        delta_pos_norm = jnp.linalg.norm(delta_pos, axis=-1, keepdims=True)
        delta_rot_norm = jnp.linalg.norm(delta_rot, axis=-1, keepdims=True)

        pos_alignment = jnp.sum(delta_pos * cmd_pos, axis=-1, keepdims=True) / (
            jnp.maximum(delta_pos_norm * cmd_pos_norm, eps)
        )
        rot_alignment = jnp.sum(delta_rot * cmd_rot, axis=-1, keepdims=True) / (
            jnp.maximum(delta_rot_norm * cmd_rot_norm, eps)
        )

        pos_progress_ratio = jnp.tanh(pos_proj / jnp.maximum(cmd_pos_norm, eps))
        pos_residual_ratio = jnp.tanh(
            jnp.linalg.norm(pos_orth, axis=-1, keepdims=True) / jnp.maximum(cmd_pos_norm, eps)
        )
        rot_progress_ratio = jnp.tanh(rot_proj / jnp.maximum(cmd_rot_norm, eps))
        rot_residual_ratio = jnp.tanh(
            jnp.linalg.norm(rot_orth, axis=-1, keepdims=True) / jnp.maximum(cmd_rot_norm, eps)
        )

        pos_alignment = jnp.clip(pos_alignment, -1.0, 1.0)
        rot_alignment = jnp.clip(rot_alignment, -1.0, 1.0)

        pos_low_progress = _bounded_inverse_feature(jnp.abs(pos_progress_ratio), smallness_tau)
        pos_low_residual = _bounded_inverse_feature(pos_residual_ratio, smallness_tau)
        pos_low_alignment_mag = _bounded_inverse_feature(jnp.abs(pos_alignment), smallness_tau)
        rot_low_progress = _bounded_inverse_feature(jnp.abs(rot_progress_ratio), smallness_tau)
        rot_low_residual = _bounded_inverse_feature(rot_residual_ratio, smallness_tau)
        rot_low_alignment_mag = _bounded_inverse_feature(jnp.abs(rot_alignment), smallness_tau)

        pos_cmd_mag = _positive_symlog(cmd_pos_norm, magnitude_scale)
        pos_delta_mag = _positive_symlog(delta_pos_norm, magnitude_scale)
        rot_cmd_mag = _positive_symlog(cmd_rot_norm, magnitude_scale)
        rot_delta_mag = _positive_symlog(delta_rot_norm, magnitude_scale)

        return jnp.concatenate(
            [
                pos_active * pos_progress_ratio,
                pos_active * pos_residual_ratio,
                pos_active * pos_alignment,
                rot_active * rot_progress_ratio,
                rot_active * rot_residual_ratio,
                rot_active * rot_alignment,
                pos_active * pos_low_progress,
                pos_active * pos_low_residual,
                pos_active * pos_low_alignment_mag,
                rot_active * rot_low_progress,
                rot_active * rot_low_residual,
                rot_active * rot_low_alignment_mag,
                pos_active * pos_cmd_mag,
                pos_active * pos_delta_mag,
                rot_active * rot_cmd_mag,
                rot_active * rot_delta_mag,
            ],
            axis=-1,
        )

    def _motion_history(self, observations):
        if not self._use_motion_history_conditioning():
            return None

        delta_state_history = self._delta_state_history(observations)
        if self._motion_feature_type() == "raw_delta":
            return delta_state_history
        if self._motion_feature_type() == "action_conditioned":
            action_history = self._motion_action_history(observations)
            return self._build_action_conditioned_motion_history(delta_state_history, action_history)
        if self._motion_feature_type() == "action_conditioned_smallness":
            action_history = self._motion_action_history(observations)
            return self._build_action_conditioned_smallness_motion_history(delta_state_history, action_history)
        raise ValueError(
            f"Unknown motion_feature_type '{self._motion_feature_type()}'. "
            "Expected one of ('raw_delta', 'action_conditioned', 'action_conditioned_smallness')."
        )

    def _motion_embed(self, observations, params=None):
        if not self._use_motion_history_conditioning():
            return None

        motion_history = self._motion_history(observations)
        if params is None:
            return self.network.select("motion_encoder")(motion_history)
        return self.network.select("motion_encoder")(motion_history, params=params)

    def _current_physical_embed(self, force_embed, motion_embed):
        if motion_embed is None:
            return force_embed
        return jnp.concatenate([force_embed, motion_embed], axis=-1)

    def _actor_current_physical_embed(self, current_physical_embed):
        if bool(self.config.get("use_current_force_embed_in_actor", True)):
            return current_physical_embed
        return None

    def _actor_features(self, observations, params=None):
        actor_observations = self._actor_observations(observations)
        if self.config["encoder"] is None:
            if hasattr(actor_observations, "keys"):
                raise ValueError(
                    "predictive_phase_flow_bc requires `agent.encoder` when observations are dicts."
                )
            return actor_observations

        if params is None:
            return self.network.select("actor_encoder")(actor_observations)
        return self.network.select("actor_encoder")(actor_observations, params=params)

    def _conditioning_context(self, observations, params=None):
        actor_features = self._actor_features(observations, params=params)
        force_embed = self.network.select("force_encoder")(
            self._force_history(observations),
            params=params,
        )
        motion_embed = self._motion_embed(observations, params=params)
        current_physical_embed = self._current_physical_embed(force_embed, motion_embed)
        return actor_features, force_embed, motion_embed, current_physical_embed

    def _action_sequence(self, actions):
        if self.config["action_chunking"]:
            return actions
        return actions[..., :1, :]

    def _flat_actions_to_sequence(self, flat_actions):
        flat_actions = self._robot_action_slice(flat_actions)
        if self.config["action_chunking"]:
            return jnp.reshape(
                flat_actions,
                (flat_actions.shape[0], self.config["horizon_length"], self.config["action_dim"]),
            )
        return flat_actions[:, None, :]

    def _sequence_to_flat_actions(self, action_sequence):
        action_sequence = jnp.asarray(action_sequence)
        if self.config["action_chunking"]:
            return jnp.reshape(action_sequence, (action_sequence.shape[0], -1))
        return action_sequence[:, 0, :]

    def _robot_action_flat_dim(self):
        return int(self.config["action_dim"]) * (
            int(self.config["horizon_length"]) if self.config["action_chunking"] else 1
        )

    def _single_step_action_loss_mask(self, dtype=jnp.float32):
        mode = str(self.config.get("action_loss_mode", "all")).lower()
        action_dim = int(self.config["action_dim"])
        if mode in ("all", "full", "none", "default"):
            return jnp.ones((action_dim,), dtype=dtype)

        mask = jnp.zeros((action_dim,), dtype=dtype)
        if mode in ("active_arm_6d", "motion_6d", "arm_6d"):
            motion_arm = _resolve_motion_arm(self.config)
            start, end = _get_motion_action_slice(motion_arm, action_dim)
        elif mode in ("right_6d", "right_motion_6d"):
            start, end = _get_motion_action_slice("right", action_dim)
        elif mode in ("left_6d", "left_motion_6d"):
            start, end = _get_motion_action_slice("left", action_dim)
        else:
            raise ValueError(
                f"Unknown action_loss_mode '{mode}'. Expected one of "
                "('all', 'active_arm_6d', 'right_6d', 'left_6d')."
            )
        return mask.at[start:end].set(1.0)

    def _robot_action_loss_mask(self, dtype=jnp.float32):
        step_mask = self._single_step_action_loss_mask(dtype)
        if self.config["action_chunking"]:
            return jnp.tile(step_mask, int(self.config["horizon_length"]))
        return step_mask

    def _flow_action_loss_mask(self, dtype=jnp.float32):
        return self._robot_action_loss_mask(dtype)

    def _apply_robot_action_loss_mask(self, flat_actions):
        flat_actions = jnp.asarray(flat_actions)
        return flat_actions * self._robot_action_loss_mask(flat_actions.dtype)

    def _apply_action_sequence_loss_mask(self, action_sequence):
        action_sequence = jnp.asarray(action_sequence)
        return action_sequence * self._single_step_action_loss_mask(action_sequence.dtype)

    def _apply_flow_action_loss_mask(self, flat_actions):
        flat_actions = jnp.asarray(flat_actions)
        return flat_actions * self._flow_action_loss_mask(flat_actions.dtype)

    def _flow_action_dim(self):
        return self._robot_action_flat_dim()

    def _actor_output_dim(self):
        return self._flow_action_dim()

    def _robot_action_slice(self, flat_actions):
        return jnp.asarray(flat_actions)[..., : self._robot_action_flat_dim()]

    def _flow_output_slice(self, flat_outputs):
        return jnp.asarray(flat_outputs)[..., : self._flow_action_dim()]

    def _future_force_chunk(self, batch):
        if "future_force_chunk" in batch:
            return batch["future_force_chunk"]

        next_observations = batch.get("next_observations", {})
        if hasattr(next_observations, "keys"):
            if "force_history" in next_observations:
                return next_observations["force_history"][:, None, ...]
            if "ft_history" in next_observations:
                return next_observations["ft_history"][:, None, ...]

        return self._force_history(batch["observations"])[:, None, ...]

    def _force_energy_per_step(self, force_chunk):
        force_chunk = jnp.asarray(force_chunk)
        if force_chunk.ndim == 2:
            force_chunk = force_chunk[:, None, :]

        if force_chunk.ndim == 4:
            force_chunk = force_chunk[..., -1, :]

        return jnp.linalg.norm(force_chunk, axis=-1)

    def _split_force_torque_energy_per_step(self, force_chunk, reduce_tail=False):
        force_chunk = jnp.asarray(force_chunk)
        if force_chunk.ndim == 2:
            force_chunk = force_chunk[:, None, :]

        if force_chunk.ndim == 4:
            force_chunk = (
                self._reduce_force_chunk_for_phase(force_chunk)
                if reduce_tail
                else force_chunk[..., -1, :]
            )

        force_energy = jnp.linalg.norm(force_chunk[..., :3], axis=-1)
        torque_energy = jnp.linalg.norm(force_chunk[..., 3:6], axis=-1)
        return force_energy, torque_energy

    def _reduce_force_chunk_for_phase(self, force_chunk):
        force_chunk = jnp.asarray(force_chunk)
        if force_chunk.ndim == 2:
            force_chunk = force_chunk[:, None, :]

        if force_chunk.ndim == 4:
            tail_window = max(1, int(self.config.get("phase_tail_window", 3)))
            tail_window = min(tail_window, force_chunk.shape[-2])
            force_chunk = jnp.mean(force_chunk[..., -tail_window:, :], axis=-2)

        return force_chunk

    def _smooth_sequence(self, values):
        window = max(1, int(self.config.get("phase_smooth_window", 1)))
        if window <= 1 or values.shape[-1] <= 1:
            return values

        pad_left = window // 2
        pad_right = window - 1 - pad_left
        padded = jnp.pad(values, ((0, 0), (pad_left, pad_right)), mode="edge")

        smoothed = 0.0
        seq_len = values.shape[-1]
        for offset in range(window):
            smoothed = smoothed + padded[:, offset : offset + seq_len]
        return smoothed / float(window)

    def _max_consecutive_true(self, mask):
        mask_t = jnp.swapaxes(mask.astype(jnp.int32), 0, 1)

        def scan_fn(carry, x):
            curr, best = carry
            curr = jnp.where(x > 0, curr + 1, 0)
            best = jnp.maximum(best, curr)
            return (curr, best), None

        init = (
            jnp.zeros(mask.shape[0], dtype=jnp.int32),
            jnp.zeros(mask.shape[0], dtype=jnp.int32),
        )
        (curr, best), _ = jax.lax.scan(scan_fn, init, mask_t)
        del curr
        return best

    def _phase_targets(self, future_force_chunk):
        mode = str(self.config.get("phase_target_mode", "norm_threshold"))
        free_threshold = float(self.config.get("contact_free_threshold", 0.35))
        contact_threshold = float(self.config.get("contact_engaged_threshold", 0.8))
        force_free_threshold = float(self.config.get("force_free_threshold", free_threshold))
        force_contact_threshold = float(self.config.get("force_contact_threshold", contact_threshold))
        torque_free_threshold = float(self.config.get("torque_free_threshold", free_threshold))
        torque_contact_threshold = float(self.config.get("torque_contact_threshold", contact_threshold))

        if mode == "derivative_dwell":
            reduced_force = self._reduce_force_chunk_for_phase(future_force_chunk)
            force_energy = self._smooth_sequence(jnp.linalg.norm(reduced_force, axis=-1))
            force_delta = jnp.concatenate(
                [
                    jnp.zeros_like(force_energy[:, :1]),
                    force_energy[:, 1:] - force_energy[:, :-1],
                ],
                axis=1,
            )
            derivative_threshold = float(self.config.get("contact_derivative_threshold", 0.15))
            dwell_steps = max(1, int(self.config.get("contact_dwell_steps", 2)))

            max_dwell = self._max_consecutive_true(force_energy >= contact_threshold)
            max_delta = jnp.max(force_delta, axis=-1)
            peak_energy = jnp.max(force_energy, axis=-1)

            phase_targets = jnp.where(
                max_dwell >= dwell_steps,
                2,
                jnp.where(
                    jnp.logical_or(max_delta >= derivative_threshold, peak_energy >= free_threshold),
                    1,
                    0,
                ),
            )
            return self._finalize_phase_targets(phase_targets)

        if mode == "split_derivative_dwell":
            reduced_force = self._reduce_force_chunk_for_phase(future_force_chunk)
            force_energy, torque_energy = self._split_force_torque_energy_per_step(
                reduced_force,
                reduce_tail=False,
            )
            force_energy = self._smooth_sequence(force_energy)
            torque_energy = self._smooth_sequence(torque_energy)

            force_delta = jnp.concatenate(
                [
                    jnp.zeros_like(force_energy[:, :1]),
                    force_energy[:, 1:] - force_energy[:, :-1],
                ],
                axis=1,
            )
            torque_delta = jnp.concatenate(
                [
                    jnp.zeros_like(torque_energy[:, :1]),
                    torque_energy[:, 1:] - torque_energy[:, :-1],
                ],
                axis=1,
            )

            force_derivative_threshold = float(
                self.config.get("force_derivative_threshold", self.config.get("contact_derivative_threshold", 0.15))
            )
            torque_derivative_threshold = float(
                self.config.get("torque_derivative_threshold", self.config.get("contact_derivative_threshold", 0.15))
            )
            dwell_steps = max(1, int(self.config.get("contact_dwell_steps", 2)))

            contact_mask = jnp.logical_or(
                force_energy >= force_contact_threshold,
                torque_energy >= torque_contact_threshold,
            )
            max_dwell = self._max_consecutive_true(contact_mask)
            max_force_delta = jnp.max(force_delta, axis=-1)
            max_torque_delta = jnp.max(torque_delta, axis=-1)
            peak_force = jnp.max(force_energy, axis=-1)
            peak_torque = jnp.max(torque_energy, axis=-1)

            phase_targets = jnp.where(
                max_dwell >= dwell_steps,
                2,
                jnp.where(
                    jnp.logical_or(
                        jnp.logical_or(max_force_delta >= force_derivative_threshold, max_torque_delta >= torque_derivative_threshold),
                        jnp.logical_or(peak_force >= force_free_threshold, peak_torque >= torque_free_threshold),
                    ),
                    1,
                    0,
                ),
            )
            return self._finalize_phase_targets(phase_targets)

        if mode == "split_norm":
            force_energy, torque_energy = self._split_force_torque_energy_per_step(
                future_force_chunk,
                reduce_tail=True,
            )
            peak_force = jnp.max(force_energy, axis=-1)
            peak_torque = jnp.max(torque_energy, axis=-1)
            terminal_force = force_energy[..., -1]
            terminal_torque = torque_energy[..., -1]

            phase_targets = jnp.where(
                jnp.logical_or(
                    terminal_force >= force_contact_threshold,
                    terminal_torque >= torque_contact_threshold,
                ),
                2,
                jnp.where(
                    jnp.logical_or(
                        peak_force >= force_free_threshold,
                        peak_torque >= torque_free_threshold,
                    ),
                    1,
                    0,
                ),
            )
            return self._finalize_phase_targets(phase_targets)

        force_energy = self._force_energy_per_step(future_force_chunk)
        peak_energy = jnp.max(force_energy, axis=-1)
        terminal_energy = force_energy[..., -1]

        phase_targets = jnp.where(
            terminal_energy >= contact_threshold,
            2,
            jnp.where(peak_energy >= free_threshold, 1, 0),
        )
        return self._finalize_phase_targets(phase_targets)

    def _routing_force_prior_target(self, batch):
        """Return a soft high-contact routing prior from future F/T change.

        The prior is intentionally computed from the dataset future F/T chunk
        during training, not from the predictor output, to avoid giving the
        predictor/router an easy scale-manipulation shortcut.
        """
        future_force = jnp.asarray(self._future_force_chunk(batch))
        if future_force.ndim == 2:
            future_force = future_force[:, None, :]
        elif future_force.ndim == 4:
            batch_size = future_force.shape[0]
            future_force = future_force.reshape(batch_size, -1, future_force.shape[-1])
        elif future_force.ndim != 3:
            raise ValueError(
                "routing_force_prior expects future_force_chunk with shape "
                f"(B,C), (B,H,C), or (B,H,T,C). Received {future_force.shape}."
            )

        current_force = jnp.asarray(self._force_history(batch["observations"]))
        if current_force.ndim == 3:
            current_force = current_force[:, -1, :]
        elif current_force.ndim == 4:
            current_force = current_force.reshape(current_force.shape[0], -1, current_force.shape[-1])[:, -1, :]
        elif current_force.ndim != 2:
            raise ValueError(
                "routing_force_prior expects current force history with shape "
                f"(B,C), (B,T,C), or (B,H,T,C). Received {current_force.shape}."
            )

        dim = min(future_force.shape[-1], current_force.shape[-1])
        future_force = future_force[..., :dim]
        current_force = current_force[..., :dim]

        use_delta = bool(self.config.get("routing_force_prior_use_delta", True))
        if use_delta:
            force_signal = future_force - current_force[:, None, :]
        else:
            force_signal = future_force

        force_dims = min(3, dim)
        force_mag = jnp.max(jnp.linalg.norm(force_signal[..., :force_dims], axis=-1), axis=-1)
        if dim >= 6:
            torque_mag = jnp.max(jnp.linalg.norm(force_signal[..., 3:6], axis=-1), axis=-1)
        else:
            torque_mag = jnp.zeros_like(force_mag)

        force_weight = float(self.config.get("routing_force_prior_force_weight", 1.0))
        torque_weight = float(self.config.get("routing_force_prior_torque_weight", 1.0))
        magnitude = force_weight * force_mag + torque_weight * torque_mag
        threshold = float(self.config.get("routing_force_prior_threshold", 4.0))
        temperature = max(float(self.config.get("routing_force_prior_temperature", 1.0)), 1e-6)
        high_contact_prior = jax.nn.sigmoid((magnitude - threshold) / temperature)
        return jax.lax.stop_gradient(high_contact_prior), jax.lax.stop_gradient(magnitude)

    def _routing_regularization_losses(self, phase_probs, batch, routing_scale, routing_aux_scale=None):
        num_experts = phase_probs.shape[-1]
        zero = jnp.array(0.0, dtype=phase_probs.dtype)
        if num_experts < 2:
            return zero, zero, zero, zero, zero, zero

        prior_weight = float(self.config.get("routing_force_prior_loss_weight", 0.0))
        balance_weight = float(self.config.get("routing_balance_loss_weight", 0.0))
        if prior_weight <= 0.0 and balance_weight <= 0.0:
            return zero, zero, zero, zero, zero, zero

        low_count = int(self.config.get("routing_force_prior_low_experts", 0) or max(1, num_experts // 2))
        low_count = max(1, min(low_count, num_experts - 1))
        eps = 1e-6
        p_low = jnp.sum(phase_probs[..., :low_count], axis=-1)
        p_high = jnp.sum(phase_probs[..., low_count:], axis=-1)

        prior_target, magnitude = self._routing_force_prior_target(batch)
        q_high = jnp.clip(prior_target, eps, 1.0 - eps)
        q_low = 1.0 - q_high
        p_low = jnp.clip(p_low, eps, 1.0)
        p_high = jnp.clip(p_high, eps, 1.0)

        loss_type = str(self.config.get("routing_force_prior_loss_type", "cross_entropy")).lower()
        if loss_type in ("kl", "soft_kl", "soft-kl", "softkl"):
            per_sample_prior = q_low * (jnp.log(q_low) - jnp.log(p_low)) + q_high * (
                jnp.log(q_high) - jnp.log(p_high)
            )
        elif loss_type in ("ce", "cross_entropy", "cross-entropy", "bce"):
            per_sample_prior = -(q_low * jnp.log(p_low) + q_high * jnp.log(p_high))
        else:
            raise ValueError(
                f"Unknown routing_force_prior_loss_type '{loss_type}'. "
                "Expected 'cross_entropy' or 'soft_kl'."
            )

        scale_source = str(self.config.get("routing_force_prior_scale_source", "actor_time")).lower()
        use_weight = bool(self.config.get("routing_force_prior_scale_by_actor_time", True))
        if scale_source in ("none", "off", "constant"):
            sample_weight = None
        elif scale_source in ("future_flow_time", "ft_time", "tactile_time") and routing_aux_scale is not None:
            sample_weight = routing_aux_scale
        elif use_weight:
            sample_weight = routing_scale
        else:
            sample_weight = None

        if sample_weight is not None:
            if hasattr(sample_weight, "ndim") and sample_weight.ndim > 0:
                if sample_weight.ndim == 2 and sample_weight.shape[-1] == 1:
                    sample_weight = jnp.squeeze(sample_weight, axis=-1)
                elif sample_weight.ndim > 1:
                    sample_weight = jnp.mean(sample_weight, axis=tuple(range(1, sample_weight.ndim)))
            else:
                sample_weight = jnp.ones_like(per_sample_prior)
            sample_weight = jax.lax.stop_gradient(sample_weight)
            routing_force_prior_loss = jnp.sum(per_sample_prior * sample_weight) / jnp.maximum(
                jnp.sum(sample_weight),
                1.0,
            )
        else:
            routing_force_prior_loss = jnp.mean(per_sample_prior)

        mean_probs = jnp.mean(phase_probs, axis=0)
        routing_balance_loss = jnp.mean(jnp.square(mean_probs - 1.0 / float(num_experts)))
        routing_prior_total = prior_weight * routing_force_prior_loss + balance_weight * routing_balance_loss
        return (
            routing_prior_total,
            routing_force_prior_loss,
            routing_balance_loss,
            jnp.mean(prior_target),
            jnp.mean(magnitude),
            jnp.mean(p_high),
        )

    def _future_flow_gate_dim(self):
        return int(self.config.get("future_flow_gate_dim", 0) or 0)

    def _future_flow_gate_enabled(self):
        return self._future_flow_gate_dim() > 0

    def _future_flow_stepwise_enabled(self):
        return bool(self.config.get("future_flow_gate_stepwise", False))

    def _future_flow_token_count(self):
        if not self._future_flow_stepwise_enabled():
            return 1
        return int(self.config["horizon_length"]) if self.config["action_chunking"] else 1

    def _future_flow_timestep_shape(self, batch_size):
        if self._future_flow_stepwise_enabled():
            return (batch_size, self._future_flow_token_count(), 1)
        return (batch_size, 1)

    def _future_flow_seed(self, batch_size, dtype):
        if not self._future_flow_gate_enabled():
            return None, None
        gate_dim = self._future_flow_gate_dim()
        if self._future_flow_stepwise_enabled():
            return (
                jnp.zeros((batch_size, self._future_flow_token_count(), gate_dim), dtype=dtype),
                jnp.zeros((batch_size, self._future_flow_token_count(), 1), dtype=dtype),
            )
        return (
            jnp.zeros((batch_size, gate_dim), dtype=dtype),
            jnp.zeros((batch_size, 1), dtype=dtype),
        )

    def _future_flow_inference_seed_state(self, batch_size, dtype, rng):
        future_flow_state, _ = self._future_flow_seed(batch_size, dtype)
        if future_flow_state is None:
            return None
        scale = float(self.config.get("future_flow_inference_seed_scale", 1.0))
        return scale * jax.random.normal(rng, future_flow_state.shape, dtype=dtype)

    def _progressive_future_flow_enabled(self):
        return bool(self.config.get("progressive_future_flow_denoising", False)) and self._future_flow_gate_enabled()

    def _future_flow_integration_steps(self):
        configured_steps = int(self.config.get("progressive_future_flow_steps", 0) or 0)
        if configured_steps <= 0:
            configured_steps = int(self.config.get("flow_steps", 1))
        return max(1, configured_steps)

    def _future_flow_training_target_embed(self, batch, params=None):
        future_force_chunk = self._future_force_chunk(batch)
        if self._future_flow_stepwise_enabled():
            return self._future_force_step_embeddings(future_force_chunk, params=params)
        if params is None:
            target_embed = self.network.select("target_force_encoder")(future_force_chunk)
        else:
            target_embed = self.network.select("target_force_encoder")(future_force_chunk, params=params)
        return jax.lax.stop_gradient(target_embed)

    def _future_flow_time_from_reference(self, reference_time, target_embed):
        if reference_time is None:
            return None

        flow_t_shape = self._future_flow_timestep_shape(target_embed.shape[0])
        ref_t = jnp.asarray(reference_time, dtype=target_embed.dtype)
        if ref_t.ndim == 1:
            ref_t = ref_t[:, None]

        if len(flow_t_shape) == 3:
            if ref_t.ndim == 2:
                ref_t = ref_t[:, None, :]
            ref_t = jnp.broadcast_to(ref_t, flow_t_shape)
        else:
            if ref_t.ndim == 3:
                ref_t = jnp.mean(ref_t, axis=1)
            ref_t = jnp.broadcast_to(ref_t, flow_t_shape)
        return jnp.clip(ref_t, 0.0, 1.0)

    def _sample_future_flow_state(self, target_embed, rng, reference_time=None):
        rng, flow_noise_rng, flow_time_rng = jax.random.split(rng, 3)
        flow_noise = jax.random.normal(flow_noise_rng, target_embed.shape)
        time_mode = str(self.config.get("future_flow_gate_time_mode", "independent")).lower()
        if time_mode in ("same", "shared", "same_as_actor", "same_as_action", "matched"):
            flow_t = self._future_flow_time_from_reference(reference_time, target_embed)
        elif time_mode in ("independent", "dual", "dual_time", "separate", "random"):
            flow_t = None
        else:
            raise ValueError(
                f"Unknown future_flow_gate_time_mode '{time_mode}'. "
                "Expected independent or same_as_actor."
            )
        if flow_t is None:
            flow_t = jax.random.uniform(
                flow_time_rng,
                self._future_flow_timestep_shape(target_embed.shape[0]),
            )

        flow_x = (1.0 - flow_t) * flow_noise + flow_t * target_embed
        target_flow = target_embed - flow_noise
        return flow_x, flow_t, target_flow, rng

    def _aggregate_future_flow_time(self, future_flow_time):
        if future_flow_time is None or future_flow_time.ndim != 3:
            return future_flow_time
        return jnp.mean(future_flow_time, axis=1)

    def _aggregate_future_flow_gate(self, future_flow_gate):
        if future_flow_gate is None or future_flow_gate.ndim != 3:
            return future_flow_gate
        mode = str(self.config.get("future_flow_gate_stepwise_pool", "mean")).lower()
        if mode in ("mean", "avg", "average"):
            return jnp.mean(future_flow_gate, axis=1)
        if mode in ("last", "final"):
            return future_flow_gate[:, -1, :]
        if mode in ("first", "initial"):
            return future_flow_gate[:, 0, :]
        if mode in ("max_norm", "peak"):
            norms = jnp.linalg.norm(future_flow_gate, axis=-1)
            idx = jnp.argmax(norms, axis=1)
            return jnp.take_along_axis(future_flow_gate, idx[:, None, None], axis=1)[:, 0, :]
        raise ValueError(
            f"Unknown future_flow_gate_stepwise_pool '{mode}'. "
            "Expected one of ('mean', 'last', 'first', 'max_norm')."
        )

    def _future_force_step_embeddings(self, future_force_chunk, params=None):
        chunk = jnp.asarray(future_force_chunk)
        if chunk.ndim == 2:
            chunk = chunk[:, None, None, :]
        elif chunk.ndim == 3:
            # Interpret (B, H, C) as one FT sample per future step.
            chunk = chunk[:, :, None, :]
        elif chunk.ndim != 4:
            raise ValueError(
                "future_flow_gate_stepwise=True expects future_force_chunk with shape "
                "(B,H,C) or (B,H,T,C). "
                f"Received {chunk.shape}."
            )

        batch_size, horizon, inner_steps, channels = chunk.shape
        flat_chunk = chunk.reshape(batch_size * horizon, inner_steps, channels)
        if params is None:
            flat_embed = self.network.select("target_force_encoder")(flat_chunk)
        else:
            flat_embed = self.network.select("target_force_encoder")(flat_chunk, params=params)
        return jax.lax.stop_gradient(flat_embed.reshape(batch_size, horizon, -1))

    def _predict_future_contact_for_actor(
        self,
        actor_features,
        action_sequence,
        force_embed,
        times=None,
        params=None,
        future_flow_seed_state=None,
    ):
        future_flow_x, future_flow_t = self._future_flow_seed(action_sequence.shape[0], action_sequence.dtype)
        if future_flow_seed_state is not None:
            future_flow_x = future_flow_seed_state
        steps = max(1, int(self.config.get("future_flow_refinement_steps", 1)))
        if not self._future_flow_gate_enabled() or steps <= 1:
            return self._predict_future_contact(
                actor_features,
                action_sequence,
                force_embed,
                times=times,
                future_flow_x=future_flow_x,
                future_flow_t=future_flow_t,
                params=params,
            )

        pred_force_embed = None
        phase_logits = None
        if bool(self.config.get("use_predicted_force_embed_in_actor", True)) or bool(
            self.config.get("use_phase_logits_in_actor", True)
        ):
            pred_force_embed, phase_logits, _ = self._predict_future_contact(
                actor_features,
                action_sequence,
                force_embed,
                times=times,
                future_flow_x=future_flow_x,
                future_flow_t=future_flow_t,
                params=params,
            )

        refined = future_flow_x
        for step_idx in range(steps):
            step_t = jnp.full(
                self._future_flow_timestep_shape(action_sequence.shape[0]),
                step_idx / float(steps),
                dtype=action_sequence.dtype,
            )
            _, _, flow_vel = self._predict_future_contact(
                actor_features,
                action_sequence,
                force_embed,
                times=times,
                future_flow_x=refined,
                future_flow_t=step_t,
                params=params,
            )
            refined = refined + flow_vel / float(steps)

        return pred_force_embed, phase_logits, refined

    def _predictor_actor_action_condition_sequence(
        self,
        actor_features,
        flat_actions,
        times,
        current_physical_embed,
        params=None,
        target_action_sequence=None,
    ):
        mode = str(self.config.get("predictor_actor_action_condition_mode", "current_noisy"))
        mode = mode.lower()
        if mode in ("current", "current_noisy", "noisy", "x_t", "xt"):
            return self._flat_actions_to_sequence(self._robot_action_slice(flat_actions))
        if mode in ("gt", "gt_action", "ground_truth", "clean_target"):
            if target_action_sequence is None:
                return self._flat_actions_to_sequence(self._robot_action_slice(flat_actions))
            action_sequence = target_action_sequence
            if bool(self.config.get("predictor_action_condition_stop_gradient", True)):
                action_sequence = jax.lax.stop_gradient(action_sequence)
            return action_sequence
        raise ValueError(
            f"Unknown predictor_actor_action_condition_mode '{mode}'. "
            "Expected current_noisy or gt_action."
        )

    def _sample_noisy_action_condition(self, action_sequence, rng, min_t=0.0, max_t=1.0):
        rng, noise_rng, time_rng = jax.random.split(rng, 3)
        noise = jax.random.normal(noise_rng, action_sequence.shape)
        min_t = jnp.asarray(min_t, dtype=action_sequence.dtype)
        max_t = jnp.asarray(max_t, dtype=action_sequence.dtype)
        action_t = jax.random.uniform(
            time_rng,
            (action_sequence.shape[0], 1),
            minval=min_t,
            maxval=max_t,
        )
        noisy_action = (1.0 - action_t[..., None]) * noise + action_t[..., None] * action_sequence
        return noisy_action, action_t, rng

    def _predictor_aux_action_condition_sequence(
        self,
        batch,
        actor_features,
        current_physical_embed,
        rng,
        params=None,
    ):
        gt_actions = self._action_sequence(batch["actions"])
        mode = str(self.config.get("predictor_aux_action_condition_mode", "auto")).lower()
        if mode == "auto":
            mode = "noisy" if bool(self.config.get("predictor_aux_use_noisy_actions", False)) else "gt"

        ones_t = jnp.ones((gt_actions.shape[0], 1), dtype=gt_actions.dtype)
        predictor_times = ones_t if bool(self.config.get("predictor_condition_on_time", False)) else None

        if mode in ("gt", "gt_action", "ground_truth", "clean_target"):
            return gt_actions, predictor_times, rng

        if mode in ("noisy", "current_noisy", "x_t", "xt"):
            min_t = float(self.config.get("predictor_aux_action_min_t", 0.0))
            max_t = float(self.config.get("predictor_aux_action_max_t", 1.0))
            return (*self._sample_noisy_action_condition(gt_actions, rng, min_t=min_t, max_t=max_t),)

        raise ValueError(
            f"Unknown predictor_aux_action_condition_mode '{mode}'. "
            "Expected gt or noisy."
        )

    def _warmup_progress(self, times):
        warmup_t = float(self.config.get("predictor_warmup_t", 0.3))
        denom = max(1.0 - warmup_t, 1e-6)
        return jnp.clip((times - warmup_t) / denom, 0.0, 1.0)

    def _actor_conditioning_times(self, times):
        if times is None:
            return None
        if bool(self.config.get("actor_time_include_warmup_progress", False)):
            return jnp.concatenate([times, self._warmup_progress(times)], axis=-1)
        return times

    def _predictor_conditioning_scale(self, times):
        if times is None:
            return 1.0
        mode = str(self.config.get("predictor_conditioning_time_gate_mode", "linear"))
        if mode == "linear":
            return self._warmup_progress(times)
        if mode == "hard":
            warmup_t = float(self.config.get("predictor_warmup_t", 0.3))
            return (times >= warmup_t).astype(times.dtype)
        if mode in ("none", "off"):
            return jnp.ones_like(times)
        if not bool(self.config.get("scale_predictor_conditioning_by_time", True)):
            # Backward-compatible alias for old no-scale variants.
            return jnp.ones_like(times)
        raise ValueError(
            f"Unknown predictor_conditioning_time_gate_mode '{mode}'. "
            "Expected one of ('linear', 'hard', 'none')."
        )

    def _predict_future_contact(
        self,
        actor_features,
        action_sequence,
        force_embed,
        times=None,
        future_flow_x=None,
        future_flow_t=None,
        params=None,
        train: bool = False,
        dropout_rng=None,
    ):
        if bool(self.config.get("stop_gradient_actor_features_for_predictor", True)):
            actor_features = jax.lax.stop_gradient(actor_features)
        if bool(self.config.get("stop_gradient_force_for_predictor", False)):
            force_embed = jax.lax.stop_gradient(force_embed)

        action_sequence = self._apply_action_sequence_loss_mask(action_sequence)
        if bool(self.config.get("predictor_ignore_actions", False)):
            action_sequence = jnp.zeros_like(action_sequence)

        predictor_times = times if bool(self.config.get("predictor_condition_on_time", False)) else None
        predictor_apply_kwargs = {"train": train}
        if train and float(self.config.get("predictor_mlp_dropout_rate", 0.0)) > 0.0:
            if dropout_rng is None:
                dropout_rng = self.rng
            predictor_apply_kwargs["rngs"] = {"dropout": dropout_rng}

        if params is None:
            return self.network.select("contact_predictor")(
                actor_features,
                action_sequence,
                force_embed,
                predictor_times,
                future_flow_x,
                future_flow_t,
                **predictor_apply_kwargs,
            )
        return self.network.select("contact_predictor")(
            actor_features,
            action_sequence,
            force_embed,
            predictor_times,
            future_flow_x,
            future_flow_t,
            params=params,
            **predictor_apply_kwargs,
        )

    def _prepare_actor_predictor_conditioning(
        self,
        pred_force_embed,
        phase_logits,
        future_flow_gate_embed,
        times,
    ):
        routing_scale = self._predictor_conditioning_scale(times)

        if pred_force_embed is not None:
            pred_force_embed = pred_force_embed * routing_scale
        if phase_logits is not None:
            phase_logits = phase_logits * routing_scale
        if future_flow_gate_embed is not None:
            future_flow_gate_scale = float(self.config.get("future_flow_gate_condition_scale", 1.0))
            future_routing_scale = routing_scale
            if self._progressive_future_flow_enabled() and not bool(
                self.config.get("progressive_future_flow_scale_by_action_time", False)
            ):
                future_routing_scale = jnp.ones_like(routing_scale)
            if future_flow_gate_embed.ndim == 3 and hasattr(future_routing_scale, "ndim") and future_routing_scale.ndim == 2:
                scaled_routing = future_routing_scale[:, None, :]
            else:
                scaled_routing = future_routing_scale
            future_flow_gate_embed = future_flow_gate_embed * scaled_routing * future_flow_gate_scale
            future_flow_gate_embed = self._aggregate_future_flow_gate(future_flow_gate_embed)

        default_detach = bool(self.config.get("detach_predictor_from_actor", True))
        use_predicted_force_embed = bool(self.config.get("use_predicted_force_embed_in_actor", True))
        use_phase_logits = bool(self.config.get("use_phase_logits_in_actor", True))
        use_future_flow_gate = bool(self.config.get("use_future_flow_gate_in_actor", False))

        if not use_predicted_force_embed:
            pred_force_embed = None
        elif bool(self.config.get("detach_predictor_force_embed_from_actor", default_detach)):
            pred_force_embed = jax.lax.stop_gradient(pred_force_embed)

        if not use_phase_logits:
            phase_logits = None
        elif bool(self.config.get("detach_predictor_phase_logits_from_actor", default_detach)):
            phase_logits = jax.lax.stop_gradient(phase_logits)

        if not use_future_flow_gate:
            future_flow_gate_embed = None
        elif future_flow_gate_embed is not None and bool(
            self.config.get("detach_predictor_future_flow_gate_from_actor", default_detach)
        ):
            future_flow_gate_embed = jax.lax.stop_gradient(future_flow_gate_embed)

        return pred_force_embed, phase_logits, future_flow_gate_embed, routing_scale

    def bc_loss(self, batch, grad_params, rng, context=None, train_step=None):
        if self.config["action_chunking"]:
            batch_actions = jnp.reshape(batch["actions"], (batch["actions"].shape[0], -1))
        else:
            batch_actions = batch["actions"][..., 0, :]

        batch_size, action_dim = batch_actions.shape
        rng, x_rng, t_rng, future_actor_flow_rng, actor_dropout_rng = jax.random.split(rng, 5)

        x_0 = jax.random.normal(x_rng, (batch_size, action_dim))
        x_1 = batch_actions
        action_loss_mask = self._flow_action_loss_mask(x_1.dtype)
        x_0 = x_0 * action_loss_mask
        x_1 = x_1 * action_loss_mask
        t = jax.random.uniform(t_rng, (batch_size, 1))
        x_t = (1 - t) * x_0 + t * x_1
        vel = x_1 - x_0

        if context is None:
            context = self._conditioning_context(batch["observations"], params=grad_params)
        actor_features, force_embed, motion_embed, current_physical_embed = context

        use_predicted_force_in_actor = bool(self.config.get("use_predicted_force_embed_in_actor", True))
        use_phase_logits_in_actor = bool(self.config.get("use_phase_logits_in_actor", True))
        use_future_flow_gate_in_actor = bool(self.config.get("use_future_flow_gate_in_actor", False))
        use_predictor_in_actor = (
            use_predicted_force_in_actor
            or use_phase_logits_in_actor
            or use_future_flow_gate_in_actor
        )
        pred_force_embed = None
        phase_logits = None
        future_flow_gate_embed = None
        future_flow_gate_time = None
        predictor_actor_action_sequence = None
        if use_predictor_in_actor:
            predictor_actor_action_sequence = self._predictor_actor_action_condition_sequence(
                actor_features,
                x_t,
                t,
                current_physical_embed,
                params=grad_params,
                target_action_sequence=self._action_sequence(batch["actions"]),
            )
            if self._progressive_future_flow_enabled() and use_future_flow_gate_in_actor:
                future_flow_target_embed = self._future_flow_training_target_embed(
                    batch,
                    params=grad_params,
                )
                (
                    future_flow_gate_embed,
                    future_flow_gate_time,
                    _,
                    _,
                ) = self._sample_future_flow_state(
                    future_flow_target_embed,
                    future_actor_flow_rng,
                    reference_time=t,
                )
                if use_predicted_force_in_actor or use_phase_logits_in_actor:
                    pred_force_embed, phase_logits, _ = self._predict_future_contact(
                        actor_features,
                        predictor_actor_action_sequence,
                        current_physical_embed,
                        times=t,
                        future_flow_x=future_flow_gate_embed,
                        future_flow_t=future_flow_gate_time,
                        params=grad_params,
                    )
            else:
                pred_force_embed, phase_logits, future_flow_gate_embed = self._predict_future_contact_for_actor(
                    actor_features,
                    predictor_actor_action_sequence,
                    current_physical_embed,
                    times=t,
                    params=grad_params,
                )
        (
            actor_pred_force_embed,
            actor_phase_logits,
            actor_future_flow_gate_embed,
            routing_scale,
        ) = self._prepare_actor_predictor_conditioning(
            pred_force_embed,
            phase_logits,
            future_flow_gate_embed,
            t,
        )
        actor_aux_force_loss_weight = float(self.config.get("actor_aux_force_loss_weight", 0.0))
        actor_times = self._actor_conditioning_times(t)
        actor_future_flow_gate_time = self._aggregate_future_flow_time(future_flow_gate_time)
        actor_apply_kwargs = {"train": True}
        if float(self.config.get("actor_mlp_dropout_rate", 0.0)) > 0.0:
            actor_apply_kwargs["rngs"] = {"dropout": actor_dropout_rng}
        actor_outputs = self.network.select("actor_bc_flow")(
            actor_features,
            x_t,
            actor_times,
            force_embed=self._actor_current_physical_embed(current_physical_embed),
            predicted_force_embed=actor_pred_force_embed,
            phase_logits=actor_phase_logits,
            future_flow_gate_embed=actor_future_flow_gate_embed,
            future_flow_gate_time=actor_future_flow_gate_time,
            return_phase_probs=True,
            return_actor_force_pred=actor_aux_force_loss_weight > 0.0,
            params=grad_params,
            **actor_apply_kwargs,
        )
        actor_aux_force_embed = None
        if actor_aux_force_loss_weight > 0.0:
            pred, phase_probs, actor_aux_force_embed = actor_outputs
        else:
            pred, phase_probs = actor_outputs

        pred_flow = self._flow_output_slice(pred)
        pred_robot_vel = self._robot_action_slice(pred_flow)
        target_robot_vel = self._robot_action_slice(vel)
        if self.config["action_chunking"]:
            pred_actions = self._action_tensor(pred_robot_vel)
            target_actions = self._action_tensor(target_robot_vel)
            sq_error = jnp.square(pred_actions - target_actions)
            step_mask = self._single_step_action_loss_mask(sq_error.dtype)
            valid_mask = batch["valid"][..., None] * step_mask
            bc_flow_loss = jnp.sum(sq_error * valid_mask) / jnp.maximum(
                jnp.sum(valid_mask),
                1.0,
            )
        else:
            pred_actions = self._action_tensor(pred_robot_vel)
            target_actions = self._action_tensor(target_robot_vel)
            robot_mask = self._robot_action_loss_mask(pred_robot_vel.dtype)
            sq_error = jnp.square(pred_robot_vel - target_robot_vel) * robot_mask
            bc_flow_loss = jnp.sum(sq_error) / jnp.maximum(
                pred_robot_vel.shape[0] * jnp.sum(robot_mask),
                1.0,
            )

        gripper_loss_weight = float(self.config.get("gripper_loss_weight", 0.0))
        gripper_loss = jnp.array(0.0, dtype=jnp.float32)
        if gripper_loss_weight > 0.0:
            gripper_sq_error = jnp.square(
                self._select_gripper_action_channels(pred_actions)
                - self._select_gripper_action_channels(target_actions)
            )
            if self.config["action_chunking"]:
                gripper_sq_error = gripper_sq_error * batch["valid"][..., None]
            gripper_loss = jnp.mean(gripper_sq_error)

        actor_aux_force_loss = jnp.array(0.0, dtype=jnp.float32)
        needs_future_force_target = actor_aux_force_loss_weight > 0.0
        target_force_embed = None
        if needs_future_force_target:
            target_force_embed = self.network.select("target_force_encoder")(
                self._future_force_chunk(batch),
                params=grad_params,
            )
            target_force_embed = jax.lax.stop_gradient(target_force_embed)

        if actor_aux_force_loss_weight > 0.0:
            actor_aux_force_loss = jnp.mean(
                jnp.square(actor_aux_force_embed - target_force_embed)
            )

        (
            routing_prior_total,
            routing_force_prior_loss,
            routing_balance_loss,
            routing_force_prior_target_mean,
            routing_force_prior_magnitude_mean,
            routing_force_prior_high_prob_mean,
        ) = self._routing_regularization_losses(
            phase_probs,
            batch,
            routing_scale,
            routing_aux_scale=self._aggregate_future_flow_time(future_flow_gate_time),
        )

        total_bc_loss = (
            bc_flow_loss
            + gripper_loss_weight * gripper_loss
            + actor_aux_force_loss_weight * actor_aux_force_loss
            + routing_prior_total
        )
        phase_entropy = -jnp.sum(phase_probs * jnp.log(jnp.clip(phase_probs, 1e-8, 1.0)), axis=-1).mean()

        info = {
            "bc_flow_loss": bc_flow_loss,
            "bc_total_loss": total_bc_loss,
            "action_loss_mask_active_dims": jnp.sum(self._single_step_action_loss_mask(jnp.float32)),
            "gripper_loss": gripper_loss,
            "gripper_loss_weight": jnp.asarray(gripper_loss_weight, dtype=jnp.float32),
            "actor_aux_force_loss": actor_aux_force_loss,
            "actor_aux_force_loss_weight": jnp.asarray(actor_aux_force_loss_weight, dtype=jnp.float32),
            "phase/entropy": phase_entropy,
            "phase/routing_scale": jnp.mean(routing_scale),
            "future_flow/progressive_actor_enabled": jnp.asarray(
                1.0 if self._progressive_future_flow_enabled() else 0.0,
                dtype=jnp.float32,
            ),
            "routing/force_prior_total": routing_prior_total,
            "routing/force_prior_loss": routing_force_prior_loss,
            "routing/balance_loss": routing_balance_loss,
            "routing/force_prior_target_mean": routing_force_prior_target_mean,
            "routing/force_prior_magnitude_mean": routing_force_prior_magnitude_mean,
            "routing/high_group_prob_mean": routing_force_prior_high_prob_mean,
            "routing/force_prior_loss_weight": jnp.asarray(
                float(self.config.get("routing_force_prior_loss_weight", 0.0)),
                dtype=jnp.float32,
            ),
            "routing/force_prior_loss_is_soft_kl": jnp.asarray(
                1.0
                if str(self.config.get("routing_force_prior_loss_type", "cross_entropy")).lower()
                in ("kl", "soft_kl", "soft-kl", "softkl")
                else 0.0,
                dtype=jnp.float32,
            ),
            "routing/balance_loss_weight": jnp.asarray(
                float(self.config.get("routing_balance_loss_weight", 0.0)),
                dtype=jnp.float32,
            ),
            "conditioning/current_force_norm": jnp.mean(jnp.linalg.norm(force_embed, axis=-1)),
        }
        if actor_aux_force_embed is not None:
            info["conditioning/actor_aux_force_pred_norm"] = jnp.mean(
                jnp.linalg.norm(actor_aux_force_embed, axis=-1)
            )
        if future_flow_gate_embed is not None:
            info["conditioning/future_flow_gate_norm"] = jnp.mean(
                jnp.linalg.norm(future_flow_gate_embed, axis=-1)
            )
        if future_flow_gate_time is not None:
            info["conditioning/future_flow_gate_time_mean"] = jnp.mean(future_flow_gate_time)
        if predictor_actor_action_sequence is not None:
            current_action_sequence = self._flat_actions_to_sequence(self._robot_action_slice(x_t))
            info["conditioning/predictor_action_condition_norm"] = jnp.mean(
                jnp.linalg.norm(predictor_actor_action_sequence, axis=-1)
            )
            info["conditioning/predictor_action_condition_delta_from_xt"] = jnp.mean(
                jnp.linalg.norm(predictor_actor_action_sequence - current_action_sequence, axis=-1)
            )
        for phase_idx, phase_name in enumerate(self._phase_label_names()):
            info[f"phase/{phase_name}_prob"] = phase_probs[..., phase_idx].mean()

        if motion_embed is not None:
            info["conditioning/current_motion_norm"] = jnp.mean(jnp.linalg.norm(motion_embed, axis=-1))
        return total_bc_loss, info

    def predictive_contact_loss(self, batch, grad_params, rng, context=None):
        if context is None:
            context = self._conditioning_context(batch["observations"], params=grad_params)
        actor_features, force_embed, motion_embed, current_physical_embed = context

        action_sequence, predictor_times, rng = self._predictor_aux_action_condition_sequence(
            batch,
            actor_features,
            current_physical_embed,
            rng,
            params=grad_params,
        )
        rng, direct_dropout_rng, flow_dropout_rng = jax.random.split(rng, 3)

        future_force_chunk = self._future_force_chunk(batch)
        target_force_embed = self.network.select("target_force_encoder")(future_force_chunk)
        target_force_embed = jax.lax.stop_gradient(target_force_embed)
        target_step_force_embed = None
        if self._future_flow_stepwise_enabled():
            target_step_force_embed = self._future_force_step_embeddings(
                future_force_chunk,
                params=grad_params,
            )

        predictive_weight = float(self.config.get("predictive_force_loss_weight", 0.0))
        phase_weight = float(self.config.get("phase_loss_weight", 0.0))
        need_direct_prediction = predictive_weight > 0.0 or phase_weight > 0.0
        if need_direct_prediction:
            pred_force_embed, phase_logits, _ = self._predict_future_contact(
                actor_features,
                action_sequence,
                current_physical_embed,
                times=predictor_times,
                params=grad_params,
                train=True,
                dropout_rng=direct_dropout_rng,
            )
        else:
            # Future-flow-gate-only runs do not use direct latent or phase heads.
            # Avoid an otherwise redundant Transformer predictor pass.
            pred_force_embed = jnp.zeros_like(target_force_embed)
            phase_logits = jnp.zeros(
                (target_force_embed.shape[0], self.config["num_contact_phases"]),
                dtype=target_force_embed.dtype,
            )

        if phase_weight > 0.0:
            phase_targets = self._phase_targets(future_force_chunk)
            phase_loss = optax.softmax_cross_entropy(
                phase_logits,
                jax.nn.one_hot(phase_targets, self.config["num_contact_phases"]),
            ).mean()
            pred_phase = jnp.argmax(phase_logits, axis=-1)
            phase_acc = jnp.mean(pred_phase == phase_targets)
            target_phase_mean = jnp.mean(phase_targets.astype(jnp.float32))
        else:
            phase_loss = jnp.array(0.0, dtype=jnp.float32)
            phase_acc = jnp.array(0.0, dtype=jnp.float32)
            target_phase_mean = jnp.array(0.0, dtype=jnp.float32)

        if predictive_weight > 0.0:
            force_pred_loss = jnp.mean(jnp.square(pred_force_embed - target_force_embed))
        else:
            force_pred_loss = jnp.array(0.0, dtype=jnp.float32)

        future_flow_gate_loss = jnp.array(0.0, dtype=jnp.float32)
        future_flow_gate_norm = jnp.array(0.0, dtype=jnp.float32)
        future_flow_target_norm = jnp.array(0.0, dtype=jnp.float32)
        future_flow_action_condition_norm = jnp.array(0.0, dtype=jnp.float32)
        if self._future_flow_gate_enabled() and float(self.config.get("future_flow_gate_loss_weight", 0.0)) > 0.0:
            flow_target_embed = target_step_force_embed if target_step_force_embed is not None else target_force_embed
            flow_x, flow_t, target_flow, rng = self._sample_future_flow_state(
                flow_target_embed,
                rng,
                reference_time=predictor_times,
            )
            flow_action_sequence = action_sequence
            flow_predictor_times = predictor_times
            future_flow_action_condition_norm = jnp.mean(
                jnp.linalg.norm(flow_action_sequence, axis=-1)
            )
            _, _, future_flow_gate = self._predict_future_contact(
                actor_features,
                flow_action_sequence,
                current_physical_embed,
                times=flow_predictor_times,
                future_flow_x=flow_x,
                future_flow_t=flow_t,
                params=grad_params,
                train=True,
                dropout_rng=flow_dropout_rng,
            )
            future_flow_gate_loss = jnp.mean(jnp.square(future_flow_gate - target_flow))
            future_flow_gate_norm = jnp.mean(jnp.linalg.norm(future_flow_gate, axis=-1))
            future_flow_target_norm = jnp.mean(jnp.linalg.norm(target_flow, axis=-1))

        info = {
            "force_pred_loss": force_pred_loss,
            "phase_loss": phase_loss,
            "phase_acc": phase_acc,
            "target_phase_mean": target_phase_mean,
            "future_flow_gate_loss": future_flow_gate_loss,
            "future_flow_gate_norm": future_flow_gate_norm,
            "future_flow_target_norm": future_flow_target_norm,
            "future_flow_action_condition_norm": future_flow_action_condition_norm,
            "pred_force_norm": jnp.mean(jnp.linalg.norm(pred_force_embed, axis=-1)),
            "target_force_norm": jnp.mean(jnp.linalg.norm(target_force_embed, axis=-1)),
            "predictor/input_noise_level": jnp.mean(jnp.linalg.norm(action_sequence, axis=-1)),
            "conditioning/current_force_norm": jnp.mean(jnp.linalg.norm(force_embed, axis=-1)),
        }
        if motion_embed is not None:
            info["conditioning/current_motion_norm"] = jnp.mean(jnp.linalg.norm(motion_embed, axis=-1))
        return force_pred_loss, phase_loss, future_flow_gate_loss, info

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None, train_step=None):
        info = {}
        rng = rng if rng is not None else self.rng

        rng, bc_rng, predictive_rng = jax.random.split(rng, 3)

        bc_weight = float(self.config.get("bc_loss_weight", 1.0))
        predictive_weight = float(self.config.get("predictive_force_loss_weight", 0.0))
        phase_weight = float(self.config.get("phase_loss_weight", 0.0))
        future_flow_gate_weight = float(self.config.get("future_flow_gate_loss_weight", 0.0))
        needs_predictive = predictive_weight > 0.0 or phase_weight > 0.0 or future_flow_gate_weight > 0.0
        shared_context = None
        if bc_weight > 0.0 and needs_predictive:
            shared_context = self._conditioning_context(batch["observations"], params=grad_params)

        if bc_weight > 0.0:
            bc_loss, bc_info = self.bc_loss(
                batch,
                grad_params,
                bc_rng,
                context=shared_context,
                train_step=train_step,
            )
            for k, v in bc_info.items():
                info[f"bc/{k}"] = v
        else:
            bc_loss = jnp.array(0.0, dtype=jnp.float32)
            info["bc/bc_flow_loss"] = bc_loss

        if needs_predictive:
            force_pred_loss, phase_loss, future_flow_gate_loss, predictive_info = self.predictive_contact_loss(
                batch,
                grad_params,
                predictive_rng,
                context=shared_context,
            )
            for k, v in predictive_info.items():
                info[f"predictive/{k}"] = v
        else:
            force_pred_loss = jnp.array(0.0, dtype=jnp.float32)
            phase_loss = jnp.array(0.0, dtype=jnp.float32)
            future_flow_gate_loss = jnp.array(0.0, dtype=jnp.float32)
            info["predictive/force_pred_loss"] = force_pred_loss
            info["predictive/phase_loss"] = phase_loss
            info["predictive/future_flow_gate_loss"] = future_flow_gate_loss

        loss = (
            bc_weight * bc_loss
            + predictive_weight * force_pred_loss
            + phase_weight * phase_loss
            + future_flow_gate_weight * future_flow_gate_loss
        )
        return loss, info

    def target_update(self, network, module_name):
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config["tau"] + tp * (1 - self.config["tau"]),
            network.params[f"modules_{module_name}"],
            network.params[f"modules_target_{module_name}"],
        )
        params = flax.core.unfreeze(network.params)
        params[f"modules_target_{module_name}"] = new_target_params
        return network.replace(params=flax.core.freeze(params))

    @staticmethod
    def _update(agent, batch):
        new_rng, rng, s_rng, c_rng, modality_dropout_rng = jax.random.split(agent.rng, 5)
        img_keys = agent.config.get("img_keys")
        if isinstance(img_keys, str):
            img_keys_tuple = (img_keys,)
        else:
            img_keys_tuple = tuple(img_keys)

        front_img_keys = tuple(k for k in img_keys_tuple if k == "image_front")
        non_front_img_keys = tuple(k for k in img_keys_tuple if k != "image_front")

        p_aug = float(agent.config.get("p_aug", 0.0))
        c_aug = float(agent.config.get("c_aug", 0.0))
        front_p_aug = float(agent.config.get("front_p_aug", -1.0))
        front_c_aug = float(agent.config.get("front_c_aug", -1.0))

        if front_p_aug >= 0.0 and front_img_keys:
            s_rng, non_front_s_rng, front_s_rng = jax.random.split(s_rng, 3)
            if non_front_img_keys:
                batch, non_front_s_rng = maybe_random_crop_batch(
                    batch,
                    non_front_s_rng,
                    p_aug=p_aug,
                    padding=int(agent.config.get("aug_padding", 3)),
                    keys=("observations",),
                    img_keys=non_front_img_keys,
                )
            batch, front_s_rng = maybe_random_crop_batch(
                batch,
                front_s_rng,
                p_aug=front_p_aug,
                padding=int(agent.config.get("aug_padding", 3)),
                keys=("observations",),
                img_keys=front_img_keys,
            )
        else:
            batch, s_rng = maybe_random_crop_batch(
                batch,
                s_rng,
                p_aug=p_aug,
                padding=int(agent.config.get("aug_padding", 3)),
                keys=("observations",),
                img_keys=img_keys_tuple,
            )

        if front_c_aug >= 0.0 and front_img_keys:
            non_front_c_rng, front_c_rng = jax.random.split(c_rng)
            if non_front_img_keys:
                batch = _color_jitter_maybe_stacked(
                    batch,
                    c_aug,
                    ("observations",),
                    non_front_img_keys,
                    non_front_c_rng,
                )
            batch = _color_jitter_maybe_stacked(
                batch,
                front_c_aug,
                ("observations",),
                front_img_keys,
                front_c_rng,
            )
        else:
            batch = _color_jitter_maybe_stacked(
                batch,
                c_aug,
                ("observations",),
                img_keys_tuple,
                c_rng,
            )

        batch = _apply_actor_modality_dropout(
            batch,
            modality_dropout_rng,
            agent.config.get("actor_state_dropout_rate", 0.0),
            agent.config.get("actor_non_front_image_dropout_rate", 0.0),
            img_keys_tuple,
        )

        def loss_fn(grad_params):
            return agent.total_loss(batch, grad_params, rng=rng, train_step=agent.network.step)

        new_network, info = agent.network.apply_loss_fn(loss_fn=loss_fn)
        new_network = agent.target_update(new_network, "force_encoder")
        return agent.replace(network=new_network, rng=new_rng), info

    @jax.jit
    def update(self, batch):
        return self._update(self, batch)

    @jax.jit
    def update_batches(self, batch):
        num_updates = batch["actions"].shape[0] // self.config["batch_size"]
        reshaped_batch = jax.tree_util.tree_map(
            lambda x: x.reshape((num_updates, self.config["batch_size"]) + x.shape[1:]), batch
        )
        agent, infos = jax.lax.scan(self._update, self, reshaped_batch)
        return agent, jax.tree_util.tree_map(lambda x: x.mean(), infos)

    @jax.jit
    def sample_actions(self, observations, rng=None):
        first_leaf = jax.tree_util.tree_leaves(observations)[0]
        batch_size = first_leaf.shape[0]
        action_dim = self._flow_action_dim()

        noises = jax.random.normal(rng, (batch_size, action_dim))
        future_flow_seed_state = self._future_flow_inference_seed_state(
            batch_size,
            noises.dtype,
            jax.random.fold_in(rng, 7919),
        )
        actions = self.compute_flow_actions(observations, noises, future_flow_seed_state)
        return jnp.clip(actions, -1, 1)

    @jax.jit
    def sample_bc_actions(self, observations, rng=None):
        first_leaf = jax.tree_util.tree_leaves(observations)[0]
        batch_size = first_leaf.shape[0]
        action_dim = self._flow_action_dim()

        noises = jax.random.normal(rng, (batch_size, action_dim))
        future_flow_seed_state = self._future_flow_inference_seed_state(
            batch_size,
            noises.dtype,
            jax.random.fold_in(rng, 7919),
        )
        actions = self.compute_flow_actions(observations, noises, future_flow_seed_state)
        return jnp.clip(actions, -1, 1)

    @jax.jit
    def compute_flow_actions(self, observations, noises, future_flow_seed_state=None):
        actor_features = self._actor_features(observations)
        force_embed = self.network.select("force_encoder")(self._force_history(observations))
        motion_embed = self._motion_embed(observations)
        current_physical_embed = self._current_physical_embed(force_embed, motion_embed)

        actions = self._apply_flow_action_loss_mask(noises)
        inference_action_mode = str(
            self.config.get("predictor_inference_action_condition_mode", "same_as_actor")
        ).lower()
        if inference_action_mode in ("same", "same_as_actor", "auto"):
            inference_action_mode = str(
                self.config.get("predictor_actor_action_condition_mode", "current_noisy")
            ).lower()
        if inference_action_mode in (
            "gt",
            "gt_action",
            "ground_truth",
            "clean_target",
            "slight_noisy",
            "gt_noisy_mix",
            "gt_slight_mix",
        ):
            inference_action_mode = "current_noisy"

        prev_action_condition = self._robot_action_slice(actions)
        progressive_future_flow = self._progressive_future_flow_enabled()
        if progressive_future_flow:
            future_flow_state, future_flow_time = self._future_flow_seed(actions.shape[0], actions.dtype)
            if future_flow_seed_state is not None:
                future_flow_state = future_flow_seed_state
        else:
            future_flow_state, future_flow_time = None, None

        flow_steps = int(self.config["flow_steps"])
        for i in range(flow_steps):
            t = jnp.full((*actions.shape[:-1], 1), i / self.config["flow_steps"])
            use_predictor_in_actor = (
                bool(self.config.get("use_predicted_force_embed_in_actor", True))
                or bool(self.config.get("use_phase_logits_in_actor", True))
                or bool(self.config.get("use_future_flow_gate_in_actor", False))
            )
            pred_force_embed = None
            phase_logits = None
            future_flow_gate_embed = None
            future_flow_gate_time = None
            future_flow_delta = None
            if use_predictor_in_actor:
                if inference_action_mode in ("prev", "prev_x1", "previous", "previous_x1"):
                    predictor_action_sequence = self._flat_actions_to_sequence(prev_action_condition)
                elif inference_action_mode in ("prev_next", "previous_next"):
                    predictor_action_sequence = self._flat_actions_to_sequence(prev_action_condition)
                else:
                    predictor_action_sequence = self._flat_actions_to_sequence(
                        self._robot_action_slice(actions)
                    )

                if progressive_future_flow and bool(self.config.get("use_future_flow_gate_in_actor", False)):
                    future_steps = self._future_flow_integration_steps()
                    future_flow_gate_time = jnp.full(
                        self._future_flow_timestep_shape(actions.shape[0]),
                        jnp.minimum(i, future_steps - 1) / float(future_steps),
                        dtype=actions.dtype,
                    )
                    pred_force_embed, phase_logits, future_flow_vel = self._predict_future_contact(
                        actor_features,
                        predictor_action_sequence,
                        current_physical_embed,
                        times=t,
                        future_flow_x=future_flow_state,
                        future_flow_t=future_flow_gate_time,
                    )
                    future_flow_delta = future_flow_vel / float(future_steps)
                    condition_mode = str(
                        self.config.get("progressive_future_flow_actor_condition_mode", "current")
                    ).lower()
                    if condition_mode in ("next", "updated", "denoised"):
                        future_flow_gate_embed = future_flow_state + future_flow_delta
                    else:
                        future_flow_gate_embed = future_flow_state
                else:
                    pred_force_embed, phase_logits, future_flow_gate_embed = self._predict_future_contact_for_actor(
                        actor_features,
                        predictor_action_sequence,
                        current_physical_embed,
                        times=t,
                        future_flow_seed_state=future_flow_seed_state,
                    )
            (
                actor_pred_force_embed,
                actor_phase_logits,
                actor_future_flow_gate_embed,
                _,
            ) = self._prepare_actor_predictor_conditioning(
                pred_force_embed,
                phase_logits,
                future_flow_gate_embed,
                t,
            )
            actor_times = self._actor_conditioning_times(t)
            actor_future_flow_gate_time = self._aggregate_future_flow_time(future_flow_gate_time)
            vels = self.network.select("actor_bc_flow")(
                actor_features,
                actions,
                actor_times,
                force_embed=self._actor_current_physical_embed(current_physical_embed),
                predicted_force_embed=actor_pred_force_embed,
                phase_logits=actor_phase_logits,
                future_flow_gate_embed=actor_future_flow_gate_embed,
                future_flow_gate_time=actor_future_flow_gate_time,
            )
            vels = self._apply_flow_action_loss_mask(self._flow_output_slice(vels))
            if inference_action_mode in ("prev", "prev_x1", "previous", "previous_x1"):
                prev_action_condition = self._robot_action_slice(actions + (1.0 - t) * vels)
                prev_action_condition = jax.lax.stop_gradient(prev_action_condition)
            elif inference_action_mode in ("prev_next", "previous_next"):
                prev_action_condition = self._robot_action_slice(
                    actions + vels / self.config["flow_steps"]
                )
                prev_action_condition = jax.lax.stop_gradient(prev_action_condition)
            actions = self._apply_flow_action_loss_mask(actions + vels / self.config["flow_steps"])
            if progressive_future_flow and future_flow_delta is not None:
                future_flow_state = future_flow_state + future_flow_delta
        return jnp.clip(self._robot_action_slice(actions), -1, 1)

    @classmethod
    def create(
        cls,
        seed,
        ex_observations,
        ex_actions,
        config,
        base_actor_params=None,
    ):
        del base_actor_params

        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        force_history_length = int(config.get("force_history_length", 0) or config["horizon_length"])
        force_input_dim = int(config.get("force_input_dim", 6))
        force_latent_dim = int(config.get("force_latent_dim", 128))
        use_motion_history_conditioning = bool(config.get("use_motion_history_conditioning", False))
        motion_history_length = int(config.get("motion_history_length", 0) or force_history_length)
        motion_feature_type = str(config.get("motion_feature_type", "raw_delta"))
        motion_state_mode = str(config.get("motion_state_mode", "pose"))
        motion_slices = _get_motion_state_slices(_resolve_motion_arm(config), motion_state_mode)
        if motion_feature_type == "raw_delta":
            default_motion_input_dim = sum(end - start for start, end in motion_slices)
        elif motion_feature_type == "action_conditioned":
            default_motion_input_dim = 6
        elif motion_feature_type == "action_conditioned_smallness":
            default_motion_input_dim = 16
        else:
            raise ValueError(
                f"Unknown motion_feature_type '{motion_feature_type}'. "
                "Expected one of ('raw_delta', 'action_conditioned', 'action_conditioned_smallness')."
            )
        motion_input_dim = int(
            config.get(
                "motion_input_dim",
                default_motion_input_dim,
            )
        )
        motion_latent_dim = int(config.get("motion_latent_dim", 64))
        force_encoder_type = str(config.get("force_encoder_type", "cnn"))
        motion_encoder_type = str(config.get("motion_encoder_type", "cnn"))
        num_contact_phases = int(config.get("num_contact_phases", 3))
        future_flow_gate_dim = int(config.get("future_flow_gate_dim", 0) or 0)
        future_flow_gate_loss_weight = float(config.get("future_flow_gate_loss_weight", 0.0))
        actor_aux_force_loss_weight = float(config.get("actor_aux_force_loss_weight", 0.0))
        use_predicted_force_embed_in_actor = bool(config.get("use_predicted_force_embed_in_actor", True))
        use_phase_logits_in_actor = bool(config.get("use_phase_logits_in_actor", True))
        use_future_flow_gate_in_actor = bool(config.get("use_future_flow_gate_in_actor", False))
        if future_flow_gate_dim <= 0 and (
            use_future_flow_gate_in_actor or future_flow_gate_loss_weight > 0.0
        ):
            future_flow_gate_dim = force_latent_dim
        if future_flow_gate_dim not in (0, force_latent_dim):
            raise ValueError(
                "future_flow_gate_dim must be 0 or match force_latent_dim so the "
                "latent flow target can share the target force encoder embedding."
            )
        if bool(config.get("future_flow_gate_stepwise", False)) and str(
            config.get("future_flow_gate_head_source", "cls")
        ) not in ("future_flow_token", "flow_token", "token"):
            raise ValueError(
                "future_flow_gate_stepwise=True requires "
                "future_flow_gate_head_source='future_flow_token' so each future "
                "F/T token can predict its own flow."
            )

        config["force_history_length"] = force_history_length
        config["force_input_dim"] = force_input_dim
        config["force_latent_dim"] = force_latent_dim
        config["force_encoder_type"] = force_encoder_type
        config["motion_history_length"] = motion_history_length
        config["motion_feature_type"] = motion_feature_type
        config["motion_input_dim"] = motion_input_dim
        config["motion_latent_dim"] = motion_latent_dim
        config["motion_encoder_type"] = motion_encoder_type
        config["motion_state_mode"] = motion_state_mode
        config["num_contact_phases"] = num_contact_phases
        config["future_flow_gate_dim"] = future_flow_gate_dim

        ex_times = ex_actions[..., :1]
        if bool(config.get("actor_time_include_warmup_progress", False)):
            warmup_t = float(config.get("predictor_warmup_t", 0.3))
            denom = max(1.0 - warmup_t, 1e-6)
            ex_warmup_progress = jnp.clip((ex_times - warmup_t) / denom, 0.0, 1.0)
            actor_init_times = jnp.concatenate([ex_times, ex_warmup_progress], axis=-1)
        else:
            actor_init_times = ex_times
        action_dim = ex_actions.shape[-1]
        if config["action_chunking"]:
            full_actions = jnp.concatenate([ex_actions] * config["horizon_length"], axis=-1)
        else:
            full_actions = ex_actions
        flow_actions = full_actions
        actor_output_dim = flow_actions.shape[-1]

        actor_encoder_def = None
        if config["encoder"] is not None:
            encoder_module = encoder_modules[config["encoder"]]
            encoder_kwargs = dict(camera_views=config["img_keys"])
            if str(config["encoder"]) in (
                "robotics_wrist_dinov2",
                "robotics_wrist_dinov2_precomputed",
                "robotics_wrist_dinov2_pretrained",
                "robotics_wrist_pretrained_dinov2",
                "robotics_wrist_dinov2_mean",
            ):
                encoder_kwargs.update(
                    feature_prefix=str(config.get("dinov2_feature_prefix", "dinov2_")),
                    adapter_num_queries=int(config.get("dinov2_adapter_num_queries", 8)),
                    adapter_dim=int(config.get("dinov2_adapter_dim", 256)),
                )
            actor_encoder_def = encoder_module(**encoder_kwargs)

        actor_init_observations = _mask_force_in_observations(
            ex_observations,
            _get_force_state_slices(_resolve_force_arm(config)),
            bool(config.get("mask_ft_in_state_for_actor", True)),
        )

        dummy_force_history = _build_dummy_force_history(ex_actions, force_history_length, force_input_dim)
        dummy_motion_history = _build_dummy_motion_history(ex_actions, motion_history_length, motion_input_dim)
        dummy_force_embed = jnp.zeros((*full_actions.shape[:-1], force_latent_dim), dtype=jnp.float32)
        dummy_motion_embed = jnp.zeros((*full_actions.shape[:-1], motion_latent_dim), dtype=jnp.float32)
        if use_motion_history_conditioning:
            dummy_condition_embed = jnp.concatenate([dummy_force_embed, dummy_motion_embed], axis=-1)
        else:
            dummy_condition_embed = dummy_force_embed
        dummy_pred_force_embed = jnp.zeros((*full_actions.shape[:-1], force_latent_dim), dtype=jnp.float32)
        dummy_phase_logits = jnp.zeros((*full_actions.shape[:-1], num_contact_phases), dtype=jnp.float32)

        if ex_actions.ndim == 1:
            action_sequence_example = ex_actions[None, None, :]
        else:
            action_sequence_example = ex_actions[:, None, :]
        if config["action_chunking"]:
            action_sequence_example = jnp.repeat(
                action_sequence_example,
                config["horizon_length"],
                axis=1,
            )
        predictor_batch_shape = action_sequence_example.shape[:1]
        predictor_horizon = action_sequence_example.shape[1]

        dummy_future_flow_gate_embed = None
        dummy_future_flow_gate_time = None
        dummy_future_flow_x = None
        dummy_future_flow_t = None
        if future_flow_gate_dim > 0:
            if bool(config.get("future_flow_gate_stepwise", False)):
                dummy_future_flow_x = jnp.zeros(
                    (*predictor_batch_shape, predictor_horizon, future_flow_gate_dim),
                    dtype=jnp.float32,
                )
                dummy_future_flow_t = jnp.zeros(
                    (*predictor_batch_shape, predictor_horizon, 1),
                    dtype=jnp.float32,
                )
            else:
                dummy_future_flow_x = jnp.zeros(
                    (*predictor_batch_shape, future_flow_gate_dim),
                    dtype=jnp.float32,
                )
                dummy_future_flow_t = jnp.zeros((*predictor_batch_shape, 1), dtype=jnp.float32)
            if use_future_flow_gate_in_actor:
                dummy_future_flow_gate_embed = jnp.zeros(
                    (*full_actions.shape[:-1], future_flow_gate_dim),
                    dtype=jnp.float32,
                )
                if bool(config.get("progressive_future_flow_denoising", False)):
                    dummy_future_flow_gate_time = jnp.zeros(
                        (*full_actions.shape[:-1], 1),
                        dtype=jnp.float32,
                    )
        dummy_predictor_times = jnp.ones((*predictor_batch_shape, 1), dtype=jnp.float32)

        if actor_encoder_def is not None:
            actor_encoder_init_rng, init_rng = jax.random.split(init_rng)
            actor_encoder_variables = actor_encoder_def.init(actor_encoder_init_rng, actor_init_observations)
            actor_encoder_params = actor_encoder_variables["params"]
            actor_encoder_apply_variables = {"params": actor_encoder_params}
            actor_encoder_batch_stats = actor_encoder_variables.get("batch_stats")
            if actor_encoder_batch_stats is not None:
                actor_encoder_apply_variables["batch_stats"] = actor_encoder_batch_stats
            dummy_actor_features = actor_encoder_def.apply(
                actor_encoder_apply_variables,
                actor_init_observations,
            )
        else:
            if hasattr(actor_init_observations, "keys"):
                raise ValueError(
                    "predictive_phase_flow_bc requires `agent.encoder` for dict observations."
                )
            dummy_actor_features = actor_init_observations

        force_encoder_def = _build_temporal_encoder(
            config,
            force_encoder_type,
            force_latent_dim,
        )
        motion_encoder_def = _build_temporal_encoder(
            config,
            motion_encoder_type,
            motion_latent_dim,
        )
        contact_predictor_def = FutureForcePhasePredictor(
            latent_dim=force_latent_dim,
            num_phases=num_contact_phases,
            future_flow_gate_dim=future_flow_gate_dim,
            d_model=int(config.get("predictor_d_model", 256)),
            num_heads=int(config.get("predictor_num_heads", 4)),
            num_layers=int(config.get("predictor_num_layers", 3)),
            mlp_dim=int(config.get("predictor_mlp_dim", 256)),
            use_fourier_features=bool(config.get("predictor_condition_on_time", False)),
            fourier_feature_dim=int(config.get("fourier_feature_dim", 64)),
            future_flow_head_source=str(config.get("future_flow_gate_head_source", "cls")),
            timestep_conditioning_mode=str(config.get("predictor_timestep_conditioning_mode", "token")),
            use_cls_token=bool(config.get("predictor_use_cls_token", True)),
            mlp_state_include_actor_features=bool(
                config.get("predictor_mlp_state_include_actor_features", False)
            ),
            mlp_condition_include_actor_features=bool(
                config.get("predictor_mlp_condition_include_actor_features", True)
            ),
            mlp_dropout_rate=float(config.get("predictor_mlp_dropout_rate", 0.0)),
        )
        actor_bc_flow_def = PredictivePhaseGatedAdaLNActorVectorField(
            hidden_dims=config["actor_hidden_dims"],
            action_dim=actor_output_dim,
            num_phases=num_contact_phases,
            layer_norm=config["actor_layer_norm"],
            use_fourier_features=config["use_fourier_features"],
            fourier_feature_dim=config["fourier_feature_dim"],
            conditioning_hidden_dims=config["conditioning_hidden_dims"],
            router_temperature=float(config.get("router_temperature", 1.0)),
            use_phase_moe=bool(config.get("use_phase_moe_in_actor", True)),
            actor_force_pred_dim=force_latent_dim if actor_aux_force_loss_weight > 0.0 else 0,
            future_flow_gate_conditioning_mode=str(
                config.get("future_flow_gate_conditioning_mode", "concat")
            ),
            future_flow_gate_gate_hidden_dim=int(
                config.get("future_flow_gate_gate_hidden_dim", 128)
            ),
            future_flow_gate_gate_init_bias=float(
                config.get("future_flow_gate_gate_init_bias", 0.0)
            ),
            mlp_dropout_rate=float(config.get("actor_mlp_dropout_rate", 0.0)),
        )

        dummy_actor_condition_embed = (
            dummy_condition_embed if bool(config.get("use_current_force_embed_in_actor", True)) else None
        )

        network_info = dict(
            actor_bc_flow=(
                actor_bc_flow_def,
                (
                    dummy_actor_features,
                    flow_actions,
                    actor_init_times,
                    dummy_actor_condition_embed,
                    dummy_pred_force_embed if use_predicted_force_embed_in_actor else None,
                    dummy_phase_logits if use_phase_logits_in_actor else None,
                    dummy_future_flow_gate_embed,
                    dummy_future_flow_gate_time,
                ),
            ),
            force_encoder=(force_encoder_def, (dummy_force_history,)),
            target_force_encoder=(copy.deepcopy(force_encoder_def), (dummy_force_history,)),
            contact_predictor=(
                contact_predictor_def,
                (
                    dummy_actor_features,
                    action_sequence_example,
                    dummy_condition_embed,
                    dummy_predictor_times if bool(config.get("predictor_condition_on_time", False)) else None,
                    dummy_future_flow_x,
                    dummy_future_flow_t,
                ),
            ),
        )
        if use_motion_history_conditioning:
            network_info["motion_encoder"] = (motion_encoder_def, (dummy_motion_history,))
        if actor_encoder_def is not None:
            network_info["actor_encoder"] = (actor_encoder_def, (actor_init_observations,))

        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        network_variables = network_def.init(init_rng, **network_args)
        network_params = flax.core.unfreeze(network_variables["params"])
        network_batch_stats = network_variables.get("batch_stats")
        network_params["modules_target_force_encoder"] = copy.deepcopy(network_params["modules_force_encoder"])
        network_params = flax.core.freeze(network_params)

        def _resolve_lr(name):
            return float(config.get(name, 0.0) or config["lr"])

        def _make_tx(lr):
            if config["weight_decay"] > 0.0:
                return optax.adamw(learning_rate=lr, weight_decay=config["weight_decay"])
            return optax.adam(learning_rate=lr)

        actor_encoder_lr = _resolve_lr("actor_encoder_lr")
        force_encoder_lr = _resolve_lr("force_encoder_lr")
        motion_encoder_lr = _resolve_lr("motion_encoder_lr")
        actor_head_lr = _resolve_lr("actor_head_lr")
        predictor_lr = _resolve_lr("predictor_lr")
        default_lr = float(config["lr"])
        freeze_actor_encoder = bool(config.get("freeze_actor_encoder", False))
        freeze_force_encoder = bool(config.get("freeze_force_encoder", False))
        freeze_motion_encoder = bool(config.get("freeze_motion_encoder", False))
        freeze_actor_head = bool(config.get("freeze_actor_head", False))
        freeze_contact_predictor = bool(config.get("freeze_contact_predictor", False))

        label_tree = {}
        for key, value in network_params.items():
            if key == "modules_actor_encoder":
                label = "actor_encoder"
            elif key == "modules_force_encoder":
                label = "force_encoder"
            elif key == "modules_motion_encoder":
                label = "motion_encoder"
            elif key == "modules_contact_predictor":
                label = "predictor"
            elif key == "modules_actor_bc_flow":
                label = "actor_head"
            elif key == "modules_target_force_encoder":
                label = "target_encoder"
            else:
                label = "default"
            label_tree[key] = jax.tree_util.tree_map(lambda _: label, value)

        network_tx = optax.multi_transform(
            {
                "actor_encoder": optax.set_to_zero() if freeze_actor_encoder else _make_tx(actor_encoder_lr),
                "force_encoder": optax.set_to_zero() if freeze_force_encoder else _make_tx(force_encoder_lr),
                "motion_encoder": optax.set_to_zero() if freeze_motion_encoder else _make_tx(motion_encoder_lr),
                "predictor": optax.set_to_zero() if freeze_contact_predictor else _make_tx(predictor_lr),
                "actor_head": optax.set_to_zero() if freeze_actor_head else _make_tx(actor_head_lr),
                "target_encoder": optax.set_to_zero(),
                "default": _make_tx(default_lr),
            },
            flax.core.freeze(label_tree),
        )

        network = TrainState.create(
            network_def,
            network_params,
            tx=network_tx,
            batch_stats=network_batch_stats,
        )
        config["action_dim"] = action_dim

        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            agent_name="predictive_phase_flow_bc",
            ob_dims=ml_collections.config_dict.placeholder(dict),
            action_dim=ml_collections.config_dict.placeholder(int),
            lr=3e-4,
            actor_encoder_lr=0.0,
            force_encoder_lr=0.0,
            motion_encoder_lr=0.0,
            actor_head_lr=0.0,
            predictor_lr=0.0,
            batch_size=128, # 64
            actor_hidden_dims=(512, 512, 512),
            actor_layer_norm=False,
            flow_steps=10,
            encoder="robotics_multi_image_small",
            horizon_length=ml_collections.config_dict.placeholder(int),
            action_chunking=True,
            use_fourier_features=True,
            fourier_feature_dim=64,
            conditioning_hidden_dims=(256, 256),
            force_latent_dim=128,
            force_encoder_type="cnn",
            force_history_length=0,
            force_input_dim=6,
            force_source="auto",
            force_condition_arm="auto",
            use_motion_history_conditioning=False,
            motion_history_length=0,
            motion_feature_type="raw_delta",
            motion_input_dim=6,
            motion_latent_dim=64,
            motion_encoder_type="cnn",
            motion_condition_arm="auto",
            motion_state_mode="pose",
            motion_action_eps=1e-3,
            motion_action_threshold=1e-2,
            motion_smallness_tau=0.25,
            motion_magnitude_scale=1.0,
            temporal_cnn_features=(64, 128, 128),
            temporal_tcn_features=(64, 128, 128),
            temporal_tcn_dilations=(1, 2, 4),
            temporal_tcn_kernel_size=3,
            temporal_gru_hidden_dim=128,
            temporal_mlp_hidden_dims=(256, 256),
            temporal_hier_sample_mlp_dims=(64, 64),
            temporal_hier_intra_gru_hidden_dim=64,
            temporal_hier_inter_gru_hidden_dim=128,
            temporal_hier_attention_hidden_dim=128,
            mask_ft_in_state_for_actor=True,
            mask_state_in_actor=False,
            actor_front_roi_crop=False,
            actor_front_roi_top=0.05,
            actor_front_roi_left=0.05,
            actor_front_roi_height=0.90,
            actor_front_roi_width=0.90,
            actor_state_dropout_rate=0.0,
            actor_non_front_image_dropout_rate=0.0,
            actor_mlp_dropout_rate=0.0,
            weight_decay=0.0,
            p_aug=1.0,
            c_aug=1.0,
            front_p_aug=-1.0,
            front_c_aug=-1.0,
            img_keys=("image_wrist_right", "image_front"),
            arm_type="right",
            use_adaptive_ft_conditioning=True,
            use_current_force_embed_in_actor=True,
            num_contact_phases=3,
            use_predicted_force_embed_in_actor=True,
            use_phase_logits_in_actor=True,
            use_future_flow_gate_in_actor=False,
            use_phase_moe_in_actor=True,
            predictor_d_model=256,
            predictor_num_heads=4,
            predictor_num_layers=3,
            predictor_mlp_dim=256,
            router_temperature=1.0,
            routing_force_prior_loss_weight=0.0,
            routing_force_prior_loss_type="cross_entropy",
            routing_force_prior_threshold=4.0,
            routing_force_prior_temperature=1.0,
            routing_force_prior_force_weight=1.0,
            routing_force_prior_torque_weight=1.0,
            routing_force_prior_low_experts=0,
            routing_force_prior_use_delta=True,
            routing_force_prior_scale_by_actor_time=True,
            routing_force_prior_scale_source="actor_time",
            routing_balance_loss_weight=0.0,
            predictor_warmup_t=0.3,
            predictor_conditioning_time_gate_mode="linear",
            scale_predictor_conditioning_by_time=True,
            actor_time_include_warmup_progress=False,
            detach_predictor_from_actor=True,
            detach_predictor_force_embed_from_actor=True,
            detach_predictor_phase_logits_from_actor=True,
            detach_predictor_future_flow_gate_from_actor=True,
            stop_gradient_actor_features_for_predictor=True,
            stop_gradient_force_for_predictor=False,
            predictor_condition_on_time=False,
            predictor_aux_use_noisy_actions=False,
            predictor_aux_action_condition_mode="auto",
            predictor_aux_action_min_t=0.0,
            predictor_aux_action_max_t=1.0,
            predictor_aux_slight_noisy_min_t=0.7,
            predictor_aux_gt_prob=0.34,
            predictor_aux_noisy_prob=0.33,
            predictor_actor_action_condition_mode="current_noisy",
            predictor_inference_action_condition_mode="same_as_actor",
            predictor_action_condition_stop_gradient=True,
            predictor_ignore_actions=False,
            future_flow_gate_condition_scale=1.0,
            future_flow_inference_seed_scale=1.0,
            future_flow_gate_head_source="cls",
            predictor_timestep_conditioning_mode="token",
            predictor_use_cls_token=True,
            predictor_mlp_state_include_actor_features=False,
            predictor_mlp_condition_include_actor_features=True,
            predictor_mlp_dropout_rate=0.0,
            future_flow_gate_stepwise=False,
            future_flow_gate_stepwise_pool="mean",
            future_flow_gate_time_mode="independent",
            future_flow_refinement_steps=1,
            future_flow_gate_training_mode="default",
            future_flow_gate_inference_mode="default",
            progressive_future_flow_denoising=False,
            progressive_future_flow_steps=0,
            progressive_future_flow_actor_condition_mode="current",
            progressive_future_flow_scale_by_action_time=False,
            future_flow_gate_conditioning_mode="concat",
            future_flow_gate_gate_hidden_dim=128,
            future_flow_gate_gate_init_bias=0.0,
            phase_target_mode="split_norm",
            phase_tail_window=3,
            phase_smooth_window=1,
            contact_derivative_threshold=0.15,
            force_derivative_threshold=0.15,
            torque_derivative_threshold=0.15,
            contact_dwell_steps=2,
            bc_loss_weight=1.0,
            action_loss_mode="all",
            freeze_actor_encoder=False,
            freeze_force_encoder=False,
            freeze_motion_encoder=False,
            freeze_actor_head=False,
            freeze_contact_predictor=False,
            dinov2_feature_prefix="dinov2_",
            dinov2_adapter_num_queries=8,
            dinov2_adapter_dim=256,
            tau=0.005,
            predictive_force_loss_weight=0.0,
            phase_loss_weight=0.0,
            future_flow_gate_dim=0,
            future_flow_gate_loss_weight=0.0,
            actor_aux_force_loss_weight=0.0,
            post_actor_predictor_action_mode="x1",
            post_actor_predictor_stop_gradient_action=False,
            gripper_loss_weight=0.0,
            gripper_loss_arm="auto",
            contact_free_threshold=0.35,
            contact_engaged_threshold=0.8,
            force_free_threshold=0.35,
            force_contact_threshold=0.8,
            torque_free_threshold=0.35,
            torque_contact_threshold=0.8,
        )
    )
    return config
