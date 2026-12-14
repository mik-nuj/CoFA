import functools
import os
from typing import Sequence

import jax
import jax.image
import flax.linen as nn
import jax.numpy as jnp

from utils.networks import MLP


class ResnetStack(nn.Module):
    """ResNet stack module."""

    num_features: int
    num_blocks: int
    max_pooling: bool = True

    @nn.compact
    def __call__(self, x):
        initializer = nn.initializers.xavier_uniform()
        conv_out = nn.Conv(
            features=self.num_features,
            kernel_size=(3, 3),
            strides=1,
            kernel_init=initializer,
            padding='SAME',
        )(x)

        if self.max_pooling:
            conv_out = nn.max_pool(
                conv_out,
                window_shape=(3, 3),
                padding='SAME',
                strides=(2, 2),
            )

        for _ in range(self.num_blocks):
            block_input = conv_out
            conv_out = nn.relu(conv_out)
            conv_out = nn.Conv(
                features=self.num_features,
                kernel_size=(3, 3),
                strides=1,
                padding='SAME',
                kernel_init=initializer,
            )(conv_out)

            conv_out = nn.relu(conv_out)
            conv_out = nn.Conv(
                features=self.num_features,
                kernel_size=(3, 3),
                strides=1,
                padding='SAME',
                kernel_init=initializer,
            )(conv_out)
            conv_out += block_input

        return conv_out


class ImpalaEncoder(nn.Module):
    """IMPALA encoder."""

    width: int = 1
    stack_sizes: tuple = (16, 32, 32)
    num_blocks: int = 2
    dropout_rate: float = None
    mlp_hidden_dims: Sequence[int] = (512,)
    layer_norm: bool = False

    def setup(self):
        stack_sizes = self.stack_sizes
        self.stack_blocks = [
            ResnetStack(
                num_features=stack_sizes[i] * self.width,
                num_blocks=self.num_blocks,
            )
            for i in range(len(stack_sizes))
        ]
        if self.dropout_rate is not None:
            self.dropout = nn.Dropout(rate=self.dropout_rate)

    @nn.compact
    def __call__(self, x, train=True, cond_var=None):
        x = x.astype(jnp.float32) / 255.0

        conv_out = x

        for idx in range(len(self.stack_blocks)):
            conv_out = self.stack_blocks[idx](conv_out)
            if self.dropout_rate is not None:
                conv_out = self.dropout(conv_out, deterministic=not train)

        conv_out = nn.relu(conv_out)
        if self.layer_norm:
            conv_out = nn.LayerNorm()(conv_out)
        out = conv_out.reshape((*x.shape[:-3], -1))

        out = MLP(self.mlp_hidden_dims, activate_final=True, layer_norm=self.layer_norm)(out)

        return out


class ResNetBasicBlock(nn.Module):
    features: int
    stride: int = 1

    @nn.compact
    def __call__(self, x):
        initializer = nn.initializers.kaiming_normal()
        residual = x

        y = nn.Conv(
            features=self.features,
            kernel_size=(3, 3),
            strides=(self.stride, self.stride),
            padding="SAME",
            use_bias=False,
            kernel_init=initializer,
        )(x)
        y = nn.LayerNorm()(y)
        y = nn.relu(y)
        y = nn.Conv(
            features=self.features,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding="SAME",
            use_bias=False,
            kernel_init=initializer,
        )(y)
        y = nn.LayerNorm()(y)

        if residual.shape[-1] != self.features or self.stride != 1:
            residual = nn.Conv(
                features=self.features,
                kernel_size=(1, 1),
                strides=(self.stride, self.stride),
                padding="SAME",
                use_bias=False,
                kernel_init=initializer,
            )(residual)
            residual = nn.LayerNorm()(residual)

        return nn.relu(y + residual)


class ResNetImageEncoder(nn.Module):
    """Small-data friendly ResNet image encoder without batch-stat collections."""

    stage_blocks: Sequence[int] = (2, 2, 2, 2)
    width: int = 32
    mlp_hidden_dims: Sequence[int] = (512,)
    layer_norm: bool = True
    spatial_pool_grid: int = 4

    @nn.compact
    def __call__(self, x, train: bool = True, cond_var=None):
        del train, cond_var
        x = x.astype(jnp.float32) / 255.0

        initializer = nn.initializers.kaiming_normal()
        x = nn.Conv(
            features=self.width,
            kernel_size=(7, 7),
            strides=(2, 2),
            padding="SAME",
            use_bias=False,
            kernel_init=initializer,
            name="stem_conv",
        )(x)
        x = nn.LayerNorm(name="stem_norm")(x)
        x = nn.relu(x)
        x = nn.max_pool(x, window_shape=(3, 3), strides=(2, 2), padding="SAME")

        stage_features = (self.width, self.width * 2, self.width * 4, self.width * 8)
        for stage_idx, (features, num_blocks) in enumerate(zip(stage_features, self.stage_blocks)):
            for block_idx in range(num_blocks):
                stride = 2 if stage_idx > 0 and block_idx == 0 else 1
                x = ResNetBasicBlock(
                    features=features,
                    stride=stride,
                    name=f"stage{stage_idx + 1}_block{block_idx + 1}",
                )(x)

        if self.layer_norm:
            x = nn.LayerNorm(name="final_norm")(x)
        if int(self.spatial_pool_grid) > 0:
            target_grid = int(self.spatial_pool_grid)
            if x.shape[-3:-1] != (target_grid, target_grid):
                x = jax.image.resize(
                    x,
                    (*x.shape[:-3], target_grid, target_grid, x.shape[-1]),
                    method="bilinear",
                )
            x = jnp.reshape(x, (*x.shape[:-3], -1))
        else:
            x = jnp.mean(x, axis=(-3, -2))
        return MLP(self.mlp_hidden_dims, activate_final=True, layer_norm=self.layer_norm)(x)


class DINOv2ScratchTransformerBlock(nn.Module):
    """ViT block used for the non-pretrained DINOv2-style scratch encoder."""

    embed_dim: int = 384
    num_heads: int = 6
    mlp_ratio: int = 4

    @nn.compact
    def __call__(self, x):
        y = nn.LayerNorm(name="attn_norm")(x)
        y = nn.SelfAttention(
            num_heads=self.num_heads,
            qkv_features=self.embed_dim,
            out_features=self.embed_dim,
            deterministic=True,
            name="attn",
        )(y)
        x = x + y

        y = nn.LayerNorm(name="mlp_norm")(x)
        y = nn.Dense(self.embed_dim * self.mlp_ratio, name="mlp_fc1")(y)
        y = nn.gelu(y)
        y = nn.Dense(self.embed_dim, name="mlp_fc2")(y)
        return x + y


class DINOv2ScratchImageEncoder(nn.Module):
    """Trainable ViT/14-style image encoder initialized from scratch."""

    image_size: int = 224
    patch_size: int = 14
    embed_dim: int = 384
    depth: int = 6
    num_heads: int = 6
    mlp_ratio: int = 4
    mlp_hidden_dims: Sequence[int] = (512,)
    layer_norm: bool = True
    spatial_pool_grid: int = 4

    @nn.compact
    def __call__(self, x, train: bool = True, cond_var=None):
        del train, cond_var
        x = x.astype(jnp.float32) / 255.0
        if x.shape[-3:-1] != (self.image_size, self.image_size):
            x = jax.image.resize(
                x,
                (*x.shape[:-3], self.image_size, self.image_size, x.shape[-1]),
                method="bilinear",
            )

        mean = jnp.asarray((0.485, 0.456, 0.406), dtype=jnp.float32)
        std = jnp.asarray((0.229, 0.224, 0.225), dtype=jnp.float32)
        x = (x - mean) / std

        x = nn.Conv(
            features=self.embed_dim,
            kernel_size=(self.patch_size, self.patch_size),
            strides=(self.patch_size, self.patch_size),
            padding="VALID",
            name="patch_embed",
        )(x)
        x = x.reshape((*x.shape[:-3], x.shape[-3] * x.shape[-2], self.embed_dim))

        cls = self.param(
            "cls_token",
            nn.initializers.normal(stddev=0.02),
            (1, self.embed_dim),
        )
        cls = jnp.broadcast_to(cls, (*x.shape[:-2], 1, self.embed_dim))
        x = jnp.concatenate([cls, x], axis=-2)

        pos = self.param(
            "pos_embedding",
            nn.initializers.normal(stddev=0.02),
            (x.shape[-2], self.embed_dim),
        )
        x = x + pos

        for idx in range(self.depth):
            x = DINOv2ScratchTransformerBlock(
                embed_dim=self.embed_dim,
                num_heads=self.num_heads,
                mlp_ratio=self.mlp_ratio,
                name=f"block_{idx}",
            )(x)

        patch_tokens = x[..., 1:, :]
        num_tokens = patch_tokens.shape[-2]
        side = int(num_tokens ** 0.5)
        if side * side != num_tokens:
            raise ValueError(
                f"DINOv2ScratchImageEncoder expected square patch tokens, got {num_tokens}."
            )

        patch_tokens = patch_tokens.reshape((*patch_tokens.shape[:-2], side, side, patch_tokens.shape[-1]))
        if int(self.spatial_pool_grid) > 0:
            target_grid = int(self.spatial_pool_grid)
            if patch_tokens.shape[-3:-1] != (target_grid, target_grid):
                patch_tokens = jax.image.resize(
                    patch_tokens,
                    (*patch_tokens.shape[:-3], target_grid, target_grid, patch_tokens.shape[-1]),
                    method="bilinear",
                )
        if self.layer_norm:
            patch_tokens = nn.LayerNorm(name="out_norm")(patch_tokens)
        out = patch_tokens.reshape((*patch_tokens.shape[:-3], -1))
        return MLP(self.mlp_hidden_dims, activate_final=True, layer_norm=self.layer_norm)(out)


class FlaxModelsResNet18ImageNetEncoder(nn.Module):
    """Frozen ImageNet ResNet-18 feature backbone with a trainable projector."""

    mlp_hidden_dims: Sequence[int] = (512,)
    resize_shape: tuple = (224, 224)
    stop_gradient: bool = False
    layer_norm: bool = True
    ckpt_dir: str = "~/.cache/cofa/flaxmodels"
    spatial_pool_grid: int = 4

    def setup(self):
        try:
            import flaxmodels
        except ImportError as exc:
            raise ImportError(
                "flaxmodels is required for the ImageNet pretrained ResNet-18 encoder. "
                "Install it with: pip install --upgrade "
                "git+https://github.com/matthias-wright/flaxmodels.git"
            ) from exc

        ckpt_dir = os.path.expanduser(self.ckpt_dir) if self.ckpt_dir else None
        if ckpt_dir:
            os.makedirs(ckpt_dir, exist_ok=True)
        self.backbone = flaxmodels.ResNet18(
            output="activations",
            pretrained="imagenet",
            normalize=True,
            ckpt_dir=ckpt_dir,
        )

    @nn.compact
    def __call__(self, x, train: bool = True, cond_var=None):
        del train, cond_var
        leading_shape = x.shape[:-3]
        x = x.astype(jnp.float32)
        if x.shape[-3:-1] != self.resize_shape:
            x = jax.image.resize(
                x,
                (*x.shape[:-3], self.resize_shape[0], self.resize_shape[1], x.shape[-1]),
                method="bilinear",
            )
        x = x / 255.0
        x = jnp.reshape(x, (-1, *x.shape[-3:]))
        activations = self.backbone(x, train=False)
        features = activations["block4_1"]
        if int(self.spatial_pool_grid) > 0:
            target_grid = int(self.spatial_pool_grid)
            if features.shape[-3:-1] != (target_grid, target_grid):
                features = jax.image.resize(
                    features,
                    (*features.shape[:-3], target_grid, target_grid, features.shape[-1]),
                    method="bilinear",
                )
            features = jnp.reshape(features, (features.shape[0], -1))
        else:
            features = jnp.mean(features, axis=(-3, -2))
        features = jnp.reshape(features, (*leading_shape, features.shape[-1]))
        if self.stop_gradient:
            features = jax.lax.stop_gradient(features)
        return MLP(self.mlp_hidden_dims, activate_final=True, layer_norm=self.layer_norm)(features)


class FlaxModelsResNet18ImageNetLogitsEncoder(nn.Module):
    """Legacy ImageNet ResNet-18 encoder that projects classifier logits."""

    mlp_hidden_dims: Sequence[int] = (512,)
    resize_shape: tuple = (224, 224)
    stop_gradient: bool = True
    layer_norm: bool = True
    ckpt_dir: str = "~/.cache/cofa/flaxmodels"

    def setup(self):
        try:
            import flaxmodels
        except ImportError as exc:
            raise ImportError(
                "flaxmodels is required for the ImageNet pretrained ResNet-18 encoder. "
                "Install it with: pip install --upgrade "
                "git+https://github.com/matthias-wright/flaxmodels.git"
            ) from exc

        ckpt_dir = os.path.expanduser(self.ckpt_dir) if self.ckpt_dir else None
        if ckpt_dir:
            os.makedirs(ckpt_dir, exist_ok=True)
        self.backbone = flaxmodels.ResNet18(
            output="logits",
            pretrained="imagenet",
            normalize=True,
            ckpt_dir=ckpt_dir,
        )

    @nn.compact
    def __call__(self, x, train: bool = True, cond_var=None):
        del train, cond_var
        leading_shape = x.shape[:-3]
        x = x.astype(jnp.float32)
        if x.shape[-3:-1] != self.resize_shape:
            x = jax.image.resize(
                x,
                (*x.shape[:-3], self.resize_shape[0], self.resize_shape[1], x.shape[-1]),
                method="bilinear",
            )
        x = x / 255.0
        x = jnp.reshape(x, (-1, *x.shape[-3:]))
        features = self.backbone(x, train=False)
        features = jnp.reshape(features, (*leading_shape, features.shape[-1]))
        if self.stop_gradient:
            features = jax.lax.stop_gradient(features)
        return MLP(self.mlp_hidden_dims, activate_final=True, layer_norm=self.layer_norm)(features)

class RoboticsEncoder(nn.Module):
    """
    Multi-modal encoder for multiple image streams and proprioceptive state.
    The image encoder is shared across camera views.
    """
    image_encoder_cls: nn.Module = ImpalaEncoder
    state_hidden_dims: Sequence[int] = (512,)

    @nn.compact
    def __call__(self, observations: dict, train: bool = True):
        # Shared image encoder across camera views.
        # shared_image_encoder = self.image_encoder_cls(name="shared_image_encoder")
        
        image_features_list = []
        # Process image entries from the observation dictionary.
        image_keys = sorted([k for k in observations.keys() if k.startswith('image')])
        for key in image_keys:
            image_encoder = self.image_encoder_cls(name=f"{key}_encoder")
            image_obs = observations[key]
            # image_features = shared_image_encoder(image_obs, train=train)
            image_features = image_encoder(image_obs, train=train)
            image_features_list.append(image_features)
        # Proprioceptive state branch.
        state_obs = observations['state']
        state_features = MLP(self.state_hidden_dims, layer_norm=True, activate_final=True)(state_obs)

        # Concatenate all image and state features.
        all_features = image_features_list + [state_features]
        combined_features = jnp.concatenate(all_features, axis=-1)
        
        return combined_features


class RoboticsStateEncoder(nn.Module):
    """
    Multi-modal encoder for multiple image streams and proprioceptive state.
    The image encoder is shared across camera views.
    """
    image_encoder_cls: nn.Module = ImpalaEncoder
    state_hidden_dims: Sequence[int] = (256, 256)

    @nn.compact
    def __call__(self, observations: dict, train: bool = True):
        state_obs = observations['state']
        
        return state_obs


class RoboticsEncoder2(nn.Module):
    state_hidden_dims: Sequence[int] = (512,)

    action_hidden_dims: Sequence[int] = (512,)

    camera_views: Sequence[str] = ("image_wrist_right",)

    @nn.compact
    def __call__(self, observations: dict, actions: jnp.ndarray = None, train: bool = True):
        # Shared image encoder across camera views.
        # shared_image_encoder = self.image_encoder_cls(name="shared_image_encoder")
        
        image_features_list = []
        # Process image entries from the observation dictionary.

        # image_keys = sorted([k for k in observations.keys() if 'wrist' in k or 'head' in k])
        # image_keys = sorted([k for k in observations.keys() if 'head' in k])
        for key in self.camera_views:
            image_encoder = ImpalaEncoder(layer_norm=True, name=f"{key}_encoder")
            image_obs = observations[key]
            # image_features = shared_image_encoder(image_obs, train=train)
            image_features = image_encoder(image_obs, train=train)
            image_features_list.append(image_features)
        # Proprioceptive state branch.
        state_obs = observations['state']
        state_features = MLP(self.state_hidden_dims, layer_norm=True, activate_final=True)(state_obs)

        # Concatenate all image and state features.
        all_features = image_features_list + [state_features]

        if actions is not None:
            # Optionally append action features.
            action_features = MLP(self.action_hidden_dims, layer_norm=True, activate_final=True)(actions)
            
            all_features.append(action_features)
        
        combined_features = jnp.concatenate(all_features, axis=-1)
        
        return combined_features


def _extract_state_slices(state_obs: jnp.ndarray, state_slices: Sequence[tuple]):
    state_obs = jnp.asarray(state_obs)
    chunks = []
    for start, end in state_slices:
        if state_obs.shape[-1] < end:
            raise ValueError(
                f"State dim {state_obs.shape[-1]} is too small for F/T slice {(start, end)}."
            )
        chunks.append(state_obs[..., start:end])
    return jnp.concatenate(chunks, axis=-1)


def _extract_state_slice_norms(state_obs: jnp.ndarray, state_slices: Sequence[tuple]):
    state_obs = jnp.asarray(state_obs)
    norms = []
    for start, end in state_slices:
        if state_obs.shape[-1] < end:
            raise ValueError(
                f"State dim {state_obs.shape[-1]} is too small for F/T slice {(start, end)}."
            )
        norms.append(jnp.linalg.norm(state_obs[..., start:end], axis=-1, keepdims=True))
    return jnp.concatenate(norms, axis=-1)


def _mask_state_slices(state_obs: jnp.ndarray, state_slices: Sequence[tuple]):
    masked = jnp.asarray(state_obs)
    for start, end in state_slices:
        if masked.shape[-1] >= end:
            masked = masked.at[..., start:end].set(0.0)
    return masked


class RoboticsFTTokenEncoder(nn.Module):
    state_hidden_dims: Sequence[int] = (512,)
    ft_token_hidden_dims: Sequence[int] = (64,)
    ft_token_dim: int = 32
    ft_token_projector: str = "mlp"
    action_hidden_dims: Sequence[int] = (512,)
    camera_views: Sequence[str] = ("image_wrist_right",)
    image_encoder_cls: nn.Module = ImpalaEncoder
    force_state_slices: Sequence[tuple] = ((20, 23), (29, 32))
    mask_ft_in_state: bool = True

    @nn.compact
    def __call__(self, observations: dict, actions: jnp.ndarray = None, train: bool = True):
        image_features_list = []
        for key in self.camera_views:
            image_encoder = self.image_encoder_cls(layer_norm=True, name=f"{key}_encoder")
            image_features_list.append(image_encoder(observations[key], train=train))

        state_obs = jnp.asarray(observations["state"])
        ft_obs = _extract_state_slices(state_obs, self.force_state_slices)
        state_input = (
            _mask_state_slices(state_obs, self.force_state_slices)
            if self.mask_ft_in_state
            else state_obs
        )

        state_features = MLP(self.state_hidden_dims, layer_norm=True, activate_final=True)(state_input)
        if self.ft_token_projector == "linear":
            ft_token = nn.Dense(int(self.ft_token_dim), name="ft_token_linear")(ft_obs)
        elif self.ft_token_projector == "mlp":
            ft_token_dims = (*tuple(self.ft_token_hidden_dims), int(self.ft_token_dim))
            ft_token = MLP(ft_token_dims, layer_norm=True, activate_final=True)(ft_obs)
        else:
            raise ValueError(
                f"Unknown ft_token_projector '{self.ft_token_projector}'. "
                "Expected one of ('mlp', 'linear')."
            )

        all_features = image_features_list + [state_features, ft_token]

        if actions is not None:
            action_features = MLP(self.action_hidden_dims, layer_norm=True, activate_final=True)(actions)
            all_features.append(action_features)

        return jnp.concatenate(all_features, axis=-1)


class RoboticsFTNormConcatEncoder(nn.Module):
    state_hidden_dims: Sequence[int] = (512,)
    action_hidden_dims: Sequence[int] = (512,)
    camera_views: Sequence[str] = ("image_wrist_right",)
    image_encoder_cls: nn.Module = ImpalaEncoder
    force_state_slices: Sequence[tuple] = ((20, 23), (29, 32))
    mask_ft_in_state: bool = True

    @nn.compact
    def __call__(self, observations: dict, actions: jnp.ndarray = None, train: bool = True):
        image_features_list = []
        for key in self.camera_views:
            image_encoder = self.image_encoder_cls(layer_norm=True, name=f"{key}_encoder")
            image_features_list.append(image_encoder(observations[key], train=train))

        state_obs = jnp.asarray(observations["state"])
        ft_norms = _extract_state_slice_norms(state_obs, self.force_state_slices)
        state_input = (
            _mask_state_slices(state_obs, self.force_state_slices)
            if self.mask_ft_in_state
            else state_obs
        )

        state_features = MLP(self.state_hidden_dims, layer_norm=True, activate_final=True)(state_input)
        all_features = image_features_list + [state_features, ft_norms]

        if actions is not None:
            action_features = MLP(self.action_hidden_dims, layer_norm=True, activate_final=True)(actions)
            all_features.append(action_features)

        return jnp.concatenate(all_features, axis=-1)


class RoboticsFTHistoryConcatEncoder(nn.Module):
    state_hidden_dims: Sequence[int] = (512,)
    action_hidden_dims: Sequence[int] = (512,)
    camera_views: Sequence[str] = ("image_wrist_right",)
    image_encoder_cls: nn.Module = ImpalaEncoder
    force_state_slices: Sequence[tuple] = ((20, 23), (29, 32))
    mask_ft_in_state: bool = True
    ft_history_key: str = "ft_history"

    @nn.compact
    def __call__(self, observations: dict, actions: jnp.ndarray = None, train: bool = True):
        image_features_list = []
        for key in self.camera_views:
            image_encoder = self.image_encoder_cls(layer_norm=True, name=f"{key}_encoder")
            image_features_list.append(image_encoder(observations[key], train=train))

        if self.ft_history_key not in observations:
            raise KeyError(
                f"Expected observations['{self.ft_history_key}'] for 100Hz F/T concat encoder. "
                "Use force_source='ft_history' with datasets that contain observations/ft_history."
            )

        state_obs = jnp.asarray(observations["state"])
        state_input = (
            _mask_state_slices(state_obs, self.force_state_slices)
            if self.mask_ft_in_state
            else state_obs
        )
        ft_history = jnp.asarray(observations[self.ft_history_key])
        ft_history_flat = jnp.reshape(ft_history, (*ft_history.shape[:-2], -1))

        state_features = MLP(self.state_hidden_dims, layer_norm=True, activate_final=True)(state_input)
        all_features = image_features_list + [state_features, ft_history_flat]

        if actions is not None:
            action_features = MLP(self.action_hidden_dims, layer_norm=True, activate_final=True)(actions)
            all_features.append(action_features)

        return jnp.concatenate(all_features, axis=-1)


class RoboticsFTHistoryLinearTokenEncoder(nn.Module):
    state_hidden_dims: Sequence[int] = (512,)
    action_hidden_dims: Sequence[int] = (512,)
    camera_views: Sequence[str] = ("image_wrist_right",)
    image_encoder_cls: nn.Module = ImpalaEncoder
    force_state_slices: Sequence[tuple] = ((20, 23), (29, 32))
    mask_ft_in_state: bool = True
    ft_history_key: str = "ft_history"
    ft_history_token_dim: int = 32

    @nn.compact
    def __call__(self, observations: dict, actions: jnp.ndarray = None, train: bool = True):
        image_features_list = []
        for key in self.camera_views:
            image_encoder = self.image_encoder_cls(layer_norm=True, name=f"{key}_encoder")
            image_features_list.append(image_encoder(observations[key], train=train))

        if self.ft_history_key not in observations:
            raise KeyError(
                f"Expected observations['{self.ft_history_key}'] for 100Hz F/T linear-token encoder. "
                "Use force_source='ft_history' with datasets that contain observations/ft_history."
            )

        state_obs = jnp.asarray(observations["state"])
        state_input = (
            _mask_state_slices(state_obs, self.force_state_slices)
            if self.mask_ft_in_state
            else state_obs
        )
        ft_history = jnp.asarray(observations[self.ft_history_key])
        ft_history_flat = jnp.reshape(ft_history, (*ft_history.shape[:-2], -1))
        ft_token = nn.Dense(int(self.ft_history_token_dim), name="ft_history_token_linear")(ft_history_flat)

        state_features = MLP(self.state_hidden_dims, layer_norm=True, activate_final=True)(state_input)
        all_features = image_features_list + [state_features, ft_token]

        if actions is not None:
            action_features = MLP(self.action_hidden_dims, layer_norm=True, activate_final=True)(actions)
            all_features.append(action_features)

        return jnp.concatenate(all_features, axis=-1)


class RoboticsFTHistoryGRUTokenEncoder(nn.Module):
    state_hidden_dims: Sequence[int] = (512,)
    action_hidden_dims: Sequence[int] = (512,)
    camera_views: Sequence[str] = ("image_wrist_right",)
    image_encoder_cls: nn.Module = ImpalaEncoder
    force_state_slices: Sequence[tuple] = ((20, 23), (29, 32))
    mask_ft_in_state: bool = True
    ft_history_key: str = "ft_history"
    ft_history_token_dim: int = 32
    ft_history_gru_hidden_dim: int = 64

    @nn.compact
    def __call__(self, observations: dict, actions: jnp.ndarray = None, train: bool = True):
        image_features_list = []
        for key in self.camera_views:
            image_encoder = self.image_encoder_cls(layer_norm=True, name=f"{key}_encoder")
            image_features_list.append(image_encoder(observations[key], train=train))

        if self.ft_history_key not in observations:
            raise KeyError(
                f"Expected observations['{self.ft_history_key}'] for 100Hz F/T GRU-token encoder. "
                "Use force_source='ft_history' with datasets that contain observations/ft_history."
            )

        state_obs = jnp.asarray(observations["state"])
        state_input = (
            _mask_state_slices(state_obs, self.force_state_slices)
            if self.mask_ft_in_state
            else state_obs
        )

        ft_history = jnp.asarray(observations[self.ft_history_key])
        prefix_shape = ft_history.shape[:-2]
        time_steps = ft_history.shape[-2]
        ft_dim = ft_history.shape[-1]
        ft_sequence = jnp.reshape(ft_history, (-1, time_steps, ft_dim))

        hidden_dim = int(self.ft_history_gru_hidden_dim)
        ft_sequence = nn.Dense(hidden_dim, name="ft_history_gru_input")(ft_sequence)
        ft_sequence = nn.swish(ft_sequence)

        update_x = nn.Dense(hidden_dim, name="ft_history_gru_update_x")
        update_h = nn.Dense(hidden_dim, use_bias=False, name="ft_history_gru_update_h")
        reset_x = nn.Dense(hidden_dim, name="ft_history_gru_reset_x")
        reset_h = nn.Dense(hidden_dim, use_bias=False, name="ft_history_gru_reset_h")
        cand_x = nn.Dense(hidden_dim, name="ft_history_gru_candidate_x")
        cand_h = nn.Dense(hidden_dim, use_bias=False, name="ft_history_gru_candidate_h")

        hidden = jnp.zeros((ft_sequence.shape[0], hidden_dim), dtype=ft_sequence.dtype)
        for step_idx in range(time_steps):
            ft_t = ft_sequence[:, step_idx, :]
            update_gate = nn.sigmoid(update_x(ft_t) + update_h(hidden))
            reset_gate = nn.sigmoid(reset_x(ft_t) + reset_h(hidden))
            candidate = jnp.tanh(cand_x(ft_t) + cand_h(reset_gate * hidden))
            hidden = (1.0 - update_gate) * candidate + update_gate * hidden

        ft_token = nn.Dense(int(self.ft_history_token_dim), name="ft_history_token_proj")(hidden)
        ft_token = jnp.reshape(ft_token, (*prefix_shape, int(self.ft_history_token_dim)))

        state_features = MLP(self.state_hidden_dims, layer_norm=True, activate_final=True)(state_input)
        all_features = image_features_list + [state_features, ft_token]

        if actions is not None:
            action_features = MLP(self.action_hidden_dims, layer_norm=True, activate_final=True)(actions)
            all_features.append(action_features)

        return jnp.concatenate(all_features, axis=-1)


class RoboticsEncoder3(nn.Module):
    state_hidden_dims: Sequence[int] = (512,)

    action_hidden_dims: Sequence[int] = (512,)

    camera_views: Sequence[str] = ("image_wrist_right",)
    image_encoder_cls: nn.Module = ImpalaEncoder

    @nn.compact
    def __call__(self, observations: dict, actions: jnp.ndarray = None, train: bool = True):
        # Shared image encoder across camera views.
        # shared_image_encoder = self.image_encoder_cls(name="shared_image_encoder")
        
        image_features_list = []
        # Process image entries from the observation dictionary.
        # image_keys = sorted([k for k in observations.keys() if 'wrist' in k or 'head' in k])
        # image_keys = sorted([k for k in observations.keys() if 'head' in k])
        for key in self.camera_views:
            image_encoder = self.image_encoder_cls(layer_norm=True, name=f"{key}_encoder")
            image_obs = observations[key]
            # image_features = shared_image_encoder(image_obs, train=train)
            image_features = image_encoder(image_obs, train=train)
            image_features_list.append(image_features)
        # Proprioceptive state branch.
        state_obs = observations['state']
        state_features = MLP(self.state_hidden_dims, layer_norm=True, activate_final=True)(state_obs)

        # Concatenate all image and state features.
        all_features = image_features_list + [state_features]

        if actions is not None:
            # Optionally append action features.
            action_features = MLP(self.action_hidden_dims, layer_norm=True, activate_final=True)(actions)
            
            all_features.append(action_features)
        
        combined_features = jnp.concatenate(all_features, axis=-1)
        
        return combined_features


class DINOv2TokenAdapter(nn.Module):
    """Trainable adapter for frozen DINOv2 patch-token features."""

    num_queries: int = 8
    adapter_dim: int = 256
    output_dims: Sequence[int] = (512,)
    layer_norm: bool = True
    use_pos_embedding: bool = True
    spatial_pool_grid: int = 4

    @nn.compact
    def __call__(self, tokens):
        tokens = tokens.astype(jnp.float32)
        squeeze_batch = False

        if tokens.ndim < 2:
            raise ValueError(
                f"DINOv2TokenAdapter expected features with shape (..., tokens, dim) "
                f"or (..., dim), got {tokens.shape}."
            )

        if tokens.ndim == 2:
            # A single precomputed DINO feature usually arrives as (tokens, dim).
            # Treat it as a batch of size 1 so the token axis is preserved.
            tokens = tokens[None, ...]
            squeeze_batch = True

        x = nn.Dense(self.adapter_dim, name="input_proj")(tokens)
        if self.layer_norm:
            x = nn.LayerNorm(name="input_norm")(x)

        num_input_tokens = x.shape[-2]
        if self.use_pos_embedding:
            pos = self.param(
                "pos_embedding",
                nn.initializers.normal(stddev=0.02),
                (num_input_tokens, self.adapter_dim),
            )
            x = x + pos

        side = int(num_input_tokens ** 0.5)
        if int(self.spatial_pool_grid) > 0 and side * side == num_input_tokens:
            target_grid = int(self.spatial_pool_grid)
            x = x.reshape((*x.shape[:-2], side, side, self.adapter_dim))
            if x.shape[-3:-1] != (target_grid, target_grid):
                x = jax.image.resize(
                    x,
                    (*x.shape[:-3], target_grid, target_grid, x.shape[-1]),
                    method="bilinear",
                )
            if self.layer_norm:
                x = nn.LayerNorm(name="pooled_norm")(x)
            out = x.reshape((*x.shape[:-3], -1))
        elif self.num_queries > 0:
            queries = self.param(
                "queries",
                nn.initializers.normal(stddev=0.02),
                (self.num_queries, self.adapter_dim),
            )
            queries = jnp.broadcast_to(
                queries,
                (*x.shape[:-2], self.num_queries, self.adapter_dim),
            )
            scale = jnp.asarray(self.adapter_dim, dtype=jnp.float32) ** -0.5
            attn_logits = jnp.einsum("...qd,...td->...qt", queries, x) * scale
            attn_weights = nn.softmax(attn_logits, axis=-1)
            pooled = jnp.einsum("...qt,...td->...qd", attn_weights, x)
            if self.layer_norm:
                pooled = nn.LayerNorm(name="pooled_norm")(pooled)
            out = pooled.reshape((*pooled.shape[:-2], self.num_queries * self.adapter_dim))
        else:
            out = jnp.mean(x, axis=-2)

        out = MLP(self.output_dims, activate_final=True, layer_norm=self.layer_norm)(out)
        if squeeze_batch:
            out = out[0]
        return out


class RoboticsDINOv2TokenEncoder(nn.Module):
    """Robotics encoder that consumes precomputed DINOv2 patch-token features."""

    state_hidden_dims: Sequence[int] = (512,)
    action_hidden_dims: Sequence[int] = (512,)
    camera_views: Sequence[str] = ("image_wrist_right",)
    feature_prefix: str = "dinov2_"
    adapter_num_queries: int = 8
    adapter_dim: int = 256
    adapter_spatial_pool_grid: int = 4
    image_output_dims: Sequence[int] = (512,)

    def _feature_key(self, key):
        prefix = self.feature_prefix
        if prefix and not prefix.endswith("_"):
            prefix = f"{prefix}_"
        return f"{prefix}{key}"

    @nn.compact
    def __call__(self, observations: dict, actions: jnp.ndarray = None, train: bool = True):
        del train

        image_features_list = []
        for key in self.camera_views:
            feature_key = self._feature_key(key)
            if feature_key not in observations:
                raise KeyError(
                    f"RoboticsDINOv2TokenEncoder expected observations['{feature_key}']. "
                    "Run precompute_dinov2_features.py on the dataset first, or use a "
                    "non-DINOv2 encoder."
                )
            adapter = DINOv2TokenAdapter(
                num_queries=self.adapter_num_queries,
                adapter_dim=self.adapter_dim,
                spatial_pool_grid=self.adapter_spatial_pool_grid,
                output_dims=self.image_output_dims,
                name=f"{feature_key}_adapter",
            )
            image_features_list.append(adapter(observations[feature_key]))

        state_features = MLP(self.state_hidden_dims, layer_norm=True, activate_final=True)(
            observations["state"]
        )
        all_features = image_features_list + [state_features]

        if actions is not None:
            action_features = MLP(self.action_hidden_dims, layer_norm=True, activate_final=True)(actions)
            all_features.append(action_features)

        return jnp.concatenate(all_features, axis=-1)


encoder_modules = {
    'impala': ImpalaEncoder,
    'impala_debug': functools.partial(ImpalaEncoder, num_blocks=1, stack_sizes=(4, 4)),
    'impala_small': functools.partial(ImpalaEncoder, num_blocks=1,),
    'impala_small_deep': functools.partial(ImpalaEncoder, stack_sizes=(16, 32, 32, 32), num_blocks=1,),
    'impala_middle': functools.partial(ImpalaEncoder, stack_sizes=(32, 64, 64), mlp_hidden_dims=(512,)),
    'impala_large': functools.partial(ImpalaEncoder, stack_sizes=(64, 128, 128), mlp_hidden_dims=(1024,)),
    'resnet18': functools.partial(ResNetImageEncoder, stage_blocks=(2, 2, 2, 2)),
    'resnet24': functools.partial(ResNetImageEncoder, stage_blocks=(2, 3, 3, 3)),
    'flaxmodels_resnet18_imagenet': FlaxModelsResNet18ImageNetEncoder,
    'flaxmodels_resnet18_imagenet_grid8': functools.partial(
        FlaxModelsResNet18ImageNetEncoder, spatial_pool_grid=8
    ),
    'flaxmodels_resnet18_imagenet_frozen': functools.partial(
        FlaxModelsResNet18ImageNetEncoder, stop_gradient=True
    ),
    'flaxmodels_resnet18_imagenet_grid8_frozen': functools.partial(
        FlaxModelsResNet18ImageNetEncoder, spatial_pool_grid=8, stop_gradient=True
    ),
    'flaxmodels_resnet18_imagenet_logits': FlaxModelsResNet18ImageNetLogitsEncoder,
    'robotics_multi_image': RoboticsEncoder,
    'robotics_wrist': RoboticsEncoder2,
    'robotics_wrist_ft_token': RoboticsFTTokenEncoder,
    'robotics_wrist_ft_norm_concat': RoboticsFTNormConcatEncoder,
    'robotics_wrist_ft_history_concat': RoboticsFTHistoryConcatEncoder,
    'robotics_wrist_ft_history_linear_token': RoboticsFTHistoryLinearTokenEncoder,
    'robotics_wrist_ft_history_gru_token': RoboticsFTHistoryGRUTokenEncoder,
    'robotics_wrist_dinov2': RoboticsDINOv2TokenEncoder,
    'robotics_wrist_dinov2_precomputed': RoboticsDINOv2TokenEncoder,
    'robotics_wrist_dinov2_pretrained': RoboticsDINOv2TokenEncoder,
    'robotics_wrist_pretrained_dinov2': RoboticsDINOv2TokenEncoder,
    'robotics_wrist_dinov2_mean': functools.partial(
        RoboticsDINOv2TokenEncoder, adapter_num_queries=0
    ),
    'robotics_no_image': RoboticsStateEncoder,
}

encoder_modules['robotics_wrist_large'] = functools.partial(
    RoboticsEncoder3, image_encoder_cls=encoder_modules['impala_middle']
)

encoder_modules['robotics_wrist_resnet18'] = functools.partial(
    RoboticsEncoder3, image_encoder_cls=encoder_modules['resnet18']
)

encoder_modules['robotics_wrist_resnet24'] = functools.partial(
    RoboticsEncoder3, image_encoder_cls=encoder_modules['resnet24']
)

encoder_modules['robotics_wrist_dinov2_scratch'] = functools.partial(
    RoboticsEncoder3, image_encoder_cls=DINOv2ScratchImageEncoder
)

encoder_modules['robotics_wrist_dinov2_random'] = encoder_modules[
    'robotics_wrist_dinov2_scratch'
]

encoder_modules['robotics_wrist_resnet18_ckpt_pretrained'] = encoder_modules[
    'robotics_wrist_resnet18'
]
encoder_modules['robotics_wrist_resnet24_pretrained'] = encoder_modules['robotics_wrist_resnet24']

encoder_modules['robotics_wrist_flaxmodels_resnet18_imagenet'] = functools.partial(
    RoboticsEncoder3, image_encoder_cls=encoder_modules['flaxmodels_resnet18_imagenet']
)

encoder_modules['robotics_wrist_flaxmodels_resnet18_imagenet_grid8'] = functools.partial(
    RoboticsEncoder3, image_encoder_cls=encoder_modules['flaxmodels_resnet18_imagenet_grid8']
)

encoder_modules['robotics_wrist_flaxmodels_resnet18_imagenet_frozen'] = functools.partial(
    RoboticsEncoder3, image_encoder_cls=encoder_modules['flaxmodels_resnet18_imagenet_frozen']
)

encoder_modules['robotics_wrist_flaxmodels_resnet18_imagenet_grid8_frozen'] = functools.partial(
    RoboticsEncoder3, image_encoder_cls=encoder_modules['flaxmodels_resnet18_imagenet_grid8_frozen']
)

encoder_modules['robotics_wrist_flaxmodels_resnet18_imagenet_logits'] = functools.partial(
    RoboticsEncoder3, image_encoder_cls=encoder_modules['flaxmodels_resnet18_imagenet_logits']
)

encoder_modules['robotics_wrist_resnet18_imagenet'] = encoder_modules[
    'robotics_wrist_flaxmodels_resnet18_imagenet'
]

encoder_modules['robotics_wrist_resnet18_imagenet_grid8'] = encoder_modules[
    'robotics_wrist_flaxmodels_resnet18_imagenet_grid8'
]

encoder_modules['robotics_wrist_resnet18_imagenet_frozen'] = encoder_modules[
    'robotics_wrist_flaxmodels_resnet18_imagenet_frozen'
]

encoder_modules['robotics_wrist_resnet18_imagenet_grid8_frozen'] = encoder_modules[
    'robotics_wrist_flaxmodels_resnet18_imagenet_grid8_frozen'
]

encoder_modules['robotics_wrist_resnet18_imagenet_logits'] = encoder_modules[
    'robotics_wrist_flaxmodels_resnet18_imagenet_logits'
]

encoder_modules['robotics_wrist_resnet18_pretrained'] = encoder_modules[
    'robotics_wrist_resnet18_imagenet'
]

encoder_modules['robotics_wrist_resnet18_pretrained_grid8'] = encoder_modules[
    'robotics_wrist_resnet18_imagenet_grid8'
]

encoder_modules['robotics_wrist_resnet18_pretrained_frozen'] = encoder_modules[
    'robotics_wrist_resnet18_imagenet_frozen'
]

encoder_modules['robotics_wrist_resnet18_pretrained_grid8_frozen'] = encoder_modules[
    'robotics_wrist_resnet18_imagenet_grid8_frozen'
]

encoder_modules['robotics_wrist_resnet18_pretrained_logits'] = encoder_modules[
    'robotics_wrist_resnet18_imagenet_logits'
]

encoder_modules['robotics_wrist_ft_history_concat_resnet18_imagenet'] = functools.partial(
    RoboticsFTHistoryConcatEncoder, image_encoder_cls=encoder_modules['flaxmodels_resnet18_imagenet']
)

encoder_modules['robotics_wrist_ft_history_concat_resnet18_imagenet_grid8'] = functools.partial(
    RoboticsFTHistoryConcatEncoder,
    image_encoder_cls=encoder_modules['flaxmodels_resnet18_imagenet_grid8'],
)

encoder_modules['robotics_wrist_ft_history_concat_resnet18_imagenet_frozen'] = functools.partial(
    RoboticsFTHistoryConcatEncoder,
    image_encoder_cls=encoder_modules['flaxmodels_resnet18_imagenet_frozen'],
)

encoder_modules['robotics_wrist_ft_history_linear_token_resnet18_imagenet'] = functools.partial(
    RoboticsFTHistoryLinearTokenEncoder,
    image_encoder_cls=encoder_modules['flaxmodels_resnet18_imagenet'],
)

encoder_modules['robotics_wrist_ft_history_linear_token_resnet18_imagenet_grid8'] = functools.partial(
    RoboticsFTHistoryLinearTokenEncoder,
    image_encoder_cls=encoder_modules['flaxmodels_resnet18_imagenet_grid8'],
)

encoder_modules['robotics_wrist_ft_history_linear_token_resnet18_imagenet_frozen'] = functools.partial(
    RoboticsFTHistoryLinearTokenEncoder,
    image_encoder_cls=encoder_modules['flaxmodels_resnet18_imagenet_frozen'],
)

encoder_modules['robotics_wrist_ft_history_gru_token_resnet18_imagenet'] = functools.partial(
    RoboticsFTHistoryGRUTokenEncoder,
    image_encoder_cls=encoder_modules['flaxmodels_resnet18_imagenet'],
)

encoder_modules['robotics_wrist_ft_history_gru_token_resnet18_imagenet_grid8'] = functools.partial(
    RoboticsFTHistoryGRUTokenEncoder,
    image_encoder_cls=encoder_modules['flaxmodels_resnet18_imagenet_grid8'],
)

encoder_modules['robotics_wrist_ft_history_gru_token_resnet18_imagenet_frozen'] = functools.partial(
    RoboticsFTHistoryGRUTokenEncoder,
    image_encoder_cls=encoder_modules['flaxmodels_resnet18_imagenet_frozen'],
)

encoder_modules['robotics_wrist_ft_history_concat_resnet18_pretrained'] = encoder_modules[
    'robotics_wrist_ft_history_concat_resnet18_imagenet'
]

encoder_modules['robotics_wrist_ft_history_concat_resnet18_pretrained_grid8'] = encoder_modules[
    'robotics_wrist_ft_history_concat_resnet18_imagenet_grid8'
]

encoder_modules['robotics_wrist_ft_history_concat_resnet18_pretrained_frozen'] = encoder_modules[
    'robotics_wrist_ft_history_concat_resnet18_imagenet_frozen'
]

encoder_modules['robotics_wrist_ft_history_linear_token_resnet18_pretrained'] = encoder_modules[
    'robotics_wrist_ft_history_linear_token_resnet18_imagenet'
]

encoder_modules['robotics_wrist_ft_history_linear_token_resnet18_pretrained_grid8'] = encoder_modules[
    'robotics_wrist_ft_history_linear_token_resnet18_imagenet_grid8'
]

encoder_modules['robotics_wrist_ft_history_linear_token_resnet18_pretrained_frozen'] = encoder_modules[
    'robotics_wrist_ft_history_linear_token_resnet18_imagenet_frozen'
]

encoder_modules['robotics_wrist_ft_history_gru_token_resnet18_pretrained'] = encoder_modules[
    'robotics_wrist_ft_history_gru_token_resnet18_imagenet'
]

encoder_modules['robotics_wrist_ft_history_gru_token_resnet18_pretrained_grid8'] = encoder_modules[
    'robotics_wrist_ft_history_gru_token_resnet18_imagenet_grid8'
]

encoder_modules['robotics_wrist_ft_history_gru_token_resnet18_pretrained_frozen'] = encoder_modules[
    'robotics_wrist_ft_history_gru_token_resnet18_imagenet_frozen'
]

encoder_modules['robotics_multi_image_resnet18'] = functools.partial(
    RoboticsEncoder, image_encoder_cls=encoder_modules['resnet18']
)

encoder_modules['robotics_multi_image_resnet24'] = functools.partial(
    RoboticsEncoder, image_encoder_cls=encoder_modules['resnet24']
)

encoder_modules['robotics_multi_image_resnet18_ckpt_pretrained'] = encoder_modules[
    'robotics_multi_image_resnet18'
]
encoder_modules['robotics_multi_image_resnet24_pretrained'] = encoder_modules['robotics_multi_image_resnet24']

encoder_modules['robotics_multi_image_flaxmodels_resnet18_imagenet'] = functools.partial(
    RoboticsEncoder, image_encoder_cls=encoder_modules['flaxmodels_resnet18_imagenet']
)

encoder_modules['robotics_multi_image_flaxmodels_resnet18_imagenet_logits'] = functools.partial(
    RoboticsEncoder, image_encoder_cls=encoder_modules['flaxmodels_resnet18_imagenet_logits']
)

encoder_modules['robotics_multi_image_resnet18_imagenet'] = encoder_modules[
    'robotics_multi_image_flaxmodels_resnet18_imagenet'
]

encoder_modules['robotics_multi_image_resnet18_imagenet_logits'] = encoder_modules[
    'robotics_multi_image_flaxmodels_resnet18_imagenet_logits'
]

encoder_modules['robotics_multi_image_resnet18_pretrained'] = encoder_modules[
    'robotics_multi_image_resnet18_imagenet'
]

encoder_modules['robotics_multi_image_resnet18_pretrained_logits'] = encoder_modules[
    'robotics_multi_image_resnet18_imagenet_logits'
]

encoder_modules['robotics_multi_image_small'] = functools.partial(
    RoboticsEncoder, image_encoder_cls=encoder_modules['impala_small']
)

encoder_modules['robotics_multi_image_small_deep'] = functools.partial(
    RoboticsEncoder, image_encoder_cls=encoder_modules['impala_small_deep']
)
