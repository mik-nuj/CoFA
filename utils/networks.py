from typing import Any, Optional, Sequence

import distrax
import flax.linen as nn
import jax.numpy as jnp
import jax


def default_init(scale=1.0):
    """Default kernel initializer."""
    return nn.initializers.variance_scaling(scale, 'fan_avg', 'uniform')


def ensemblize(cls, num_qs, in_axes=None, out_axes=0, **kwargs):
    """Ensemblize a module."""
    return nn.vmap(
        cls,
        variable_axes={'params': 0, 'intermediates': 0},
        split_rngs={'params': True},
        in_axes=in_axes,
        out_axes=out_axes,
        axis_size=num_qs,
        **kwargs,
    )


class FourierFeatures(nn.Module):
    # used for timestep embedding
    output_size: int = 64
    learnable: bool = False

    @nn.compact
    def __call__(self, x: jnp.ndarray):
        if self.learnable:
            w = self.param('kernel', nn.initializers.normal(0.2),
                           (self.output_size // 2, x.shape[-1]), jnp.float32)
            f = 2 * jnp.pi * x @ w.T
        else:
            half_dim = self.output_size // 2
            freqs = jnp.log(10000) / (half_dim - 1)
            freqs = jnp.exp(jnp.arange(half_dim) * -freqs)
            # Support both scalar timesteps (..., 1) and small timestep feature
            # vectors such as [t, warmup_progress].  For the scalar case this
            # preserves the old output shape; for vector inputs it embeds each
            # scalar independently and flattens the result.
            f = x[..., None] * freqs
            f = jnp.reshape(f, (*x.shape[:-1], x.shape[-1] * half_dim))
        return jnp.concatenate([jnp.cos(f), jnp.sin(f)], axis=-1)



class Identity(nn.Module):
    """Identity layer."""

    def __call__(self, x):
        return x


class MLP(nn.Module):
    """Multi-layer perceptron.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        activations: Activation function.
        activate_final: Whether to apply activation to the final layer.
        kernel_init: Kernel initializer.
        layer_norm: Whether to apply layer normalization.
    """

    hidden_dims: Sequence[int]
    activations: Any = nn.gelu
    activate_final: bool = False
    kernel_init: Any = default_init()
    layer_norm: bool = False

    @nn.compact
    def __call__(self, x):
        for i, size in enumerate(self.hidden_dims):
            x = nn.Dense(size, kernel_init=self.kernel_init)(x)
            if i + 1 < len(self.hidden_dims) or self.activate_final:
                x = self.activations(x)
                if self.layer_norm:
                    x = nn.LayerNorm()(x)
            if i == len(self.hidden_dims) - 2:
                self.sow('intermediates', 'feature', x)
        return x


class AdaLNResidualBlock(nn.Module):
    """Residual block with adaptive layer norm modulation."""

    hidden_dim: int
    expansion: int = 4

    @nn.compact
    def __call__(self, x, cond):
        if x.shape[-1] == self.hidden_dim:
            residual = x
            h = x
        else:
            h = nn.Dense(self.hidden_dim, name="in_proj")(x)
            residual = h

        shift, scale, gate = jnp.split(
            nn.Dense(3 * self.hidden_dim, kernel_init=nn.initializers.zeros)(cond),
            3,
            axis=-1,
        )

        h = nn.LayerNorm(use_scale=False, use_bias=False)(h)
        h = h * (1.0 + scale) + shift
        h = nn.Dense(self.hidden_dim * self.expansion)(h)
        h = nn.gelu(h)
        h = nn.Dense(self.hidden_dim, kernel_init=default_init(1e-2))(h)

        return residual + jnp.tanh(gate) * h


class LogParam(nn.Module):
    """Scalar parameter module with log scale."""

    init_value: float = 1.0

    @nn.compact
    def __call__(self):
        log_value = self.param('log_value', init_fn=lambda key: jnp.full((), jnp.log(self.init_value)))
        return jnp.exp(log_value)


class TransformedWithMode(distrax.Transformed):
    """Transformed distribution with mode calculation."""

    def mode(self):
        return self.bijector.forward(self.distribution.mode())


class Actor(nn.Module):
    """Gaussian actor network.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        action_dim: Action dimension.
        layer_norm: Whether to apply layer normalization.
        log_std_min: Minimum value of log standard deviation.
        log_std_max: Maximum value of log standard deviation.
        tanh_squash: Whether to squash the action with tanh.
        state_dependent_std: Whether to use state-dependent standard deviation.
        const_std: Whether to use constant standard deviation.
        final_fc_init_scale: Initial scale of the final fully-connected layer.
        encoder: Optional encoder module to encode the inputs.
    """

    hidden_dims: Sequence[int]
    action_dim: int
    layer_norm: bool = False
    log_std_min: Optional[float] = -20
    log_std_max: Optional[float] = 2
    tanh_squash: bool = False
    state_dependent_std: bool = False
    const_std: bool = True
    final_fc_init_scale: float = 1e-2
    encoder: nn.Module = None

    def setup(self):
        self.actor_net = MLP(self.hidden_dims, activate_final=True, layer_norm=self.layer_norm)
        self.mean_net = nn.Dense(self.action_dim, kernel_init=default_init(self.final_fc_init_scale))
        if self.state_dependent_std:
            self.log_std_net = nn.Dense(self.action_dim, kernel_init=default_init(self.final_fc_init_scale))
        else:
            if not self.const_std:
                self.log_stds = self.param('log_stds', nn.initializers.zeros, (self.action_dim,))

    def __call__(
        self,
        observations,
        temperature=1.0,
    ):
        """Return action distributions.

        Args:
            observations: Observations.
            temperature: Scaling factor for the standard deviation.
        """
        if self.encoder is not None:
            inputs = self.encoder(observations)
        else:
            inputs = observations
        outputs = self.actor_net(inputs)

        means = self.mean_net(outputs)
        if self.state_dependent_std:
            log_stds = self.log_std_net(outputs)
        else:
            if self.const_std:
                log_stds = jnp.zeros_like(means)
            else:
                log_stds = self.log_stds

        log_stds = jnp.clip(log_stds, self.log_std_min, self.log_std_max)

        distribution = distrax.MultivariateNormalDiag(loc=means, scale_diag=jnp.exp(log_stds) * temperature)
        if self.tanh_squash:
            distribution = TransformedWithMode(distribution, distrax.Block(distrax.Tanh(), ndims=1))

        return distribution


class Value(nn.Module):
    """Value/critic network.

    This module can be used for both value V(s, g) and critic Q(s, a, g) functions.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        layer_norm: Whether to apply layer normalization.
        num_ensembles: Number of ensemble components.
        encoder: Optional encoder module to encode the inputs.
    """

    hidden_dims: Sequence[int]
    layer_norm: bool = True
    num_ensembles: int = 2
    encoder: nn.Module = None

    def setup(self):
        mlp_class = MLP
        if self.num_ensembles > 1:
            mlp_class = ensemblize(mlp_class, self.num_ensembles)
        value_net = mlp_class((*self.hidden_dims, 1), activate_final=False, layer_norm=self.layer_norm)

        self.value_net = value_net

    def __call__(self, observations, actions=None):
        """Return values or critic values.

        Args:
            observations: Observations.
            actions: Actions (optional).
        """
        if self.encoder is not None:
            features = self.encoder(observations)
            inputs = [features]
        else:
            inputs = [observations]

        if actions is not None:
            inputs.append(actions)
            
        inputs = jnp.concatenate(inputs, axis=-1)

        v = self.value_net(inputs).squeeze(-1)

        return v


class ActorVectorField(nn.Module):
    """Actor vector field network for flow matching.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        action_dim: Action dimension.
        layer_norm: Whether to apply layer normalization.
        encoder: Optional encoder module to encode the inputs.
    """

    hidden_dims: Sequence[int]
    action_dim: int
    layer_norm: bool = False
    encoder: nn.Module = None
    use_fourier_features: bool = False
    fourier_feature_dim: int = 64

    def setup(self) -> None:
        self.mlp = MLP((*self.hidden_dims, self.action_dim), activate_final=False, layer_norm=self.layer_norm)
        if self.use_fourier_features:
            self.ff = FourierFeatures(self.fourier_feature_dim)

    @nn.compact
    def __call__(self, observations, actions, times=None, is_encoded=False, base_actions=None):
        """Return the vectors at the given states, actions, and times (optional).

        Args:
            observations: Observations.
            actions: Actions.
            times: Times (optional).
            is_encoded: Whether the observations are already encoded.
        """
        if not is_encoded and self.encoder is not None:
            observations = self.encoder(observations, actions=base_actions)
        if times is None:
            inputs = jnp.concatenate([observations, actions], axis=-1)
        else:
            if self.use_fourier_features:
                times = self.ff(times)
            inputs = jnp.concatenate([observations, actions, times], axis=-1)

        v = self.mlp(inputs)

        return v


class AdaLNActorVectorField(nn.Module):
    """Flow matching denoiser with FT/time conditioning via adaptive layer norm."""

    hidden_dims: Sequence[int]
    action_dim: int
    layer_norm: bool = False
    use_fourier_features: bool = False
    fourier_feature_dim: int = 64
    conditioning_hidden_dims: Sequence[int] = (256, 256)

    def setup(self) -> None:
        if self.use_fourier_features:
            self.ff = FourierFeatures(self.fourier_feature_dim)

    @nn.compact
    def __call__(
        self,
        actor_features,
        actions,
        times=None,
        force_embed=None,
    ):
        cond_inputs = []
        if force_embed is not None:
            cond_inputs.append(force_embed)
        if times is not None:
            if self.use_fourier_features:
                times = self.ff(times)
            cond_inputs.append(times)

        if not cond_inputs:
            raise ValueError("AdaLNActorVectorField requires at least one conditioning input.")

        x = jnp.concatenate([actor_features, actions], axis=-1)
        cond_hidden_dims = self.conditioning_hidden_dims or (self.hidden_dims[0],)
        cond = jnp.concatenate(cond_inputs, axis=-1)
        cond = MLP(cond_hidden_dims, activate_final=True, layer_norm=self.layer_norm)(cond)

        for i, hidden_dim in enumerate(self.hidden_dims):
            x = AdaLNResidualBlock(hidden_dim=hidden_dim, name=f"adaln_block_{i}")(x, cond)

        shift, scale = jnp.split(
            nn.Dense(2 * x.shape[-1], kernel_init=nn.initializers.zeros, name="final_modulation")(cond),
            2,
            axis=-1,
        )
        x = nn.LayerNorm(use_scale=False, use_bias=False, name="final_norm")(x)
        x = x * (1.0 + scale) + shift
        x = nn.gelu(x)

        return nn.Dense(self.action_dim, kernel_init=default_init(1e-2), name="out_proj")(x)


class FutureForcePhasePredictor(nn.Module):
    """Predict future force signals from candidate actions.

    The optional future-flow head is a latent flow-matching vector field over
    the target force embedding.  It can be used as a continuous routing signal
    instead of relying on thresholded phase labels.
    """

    latent_dim: int = 128
    num_phases: int = 3
    future_flow_gate_dim: int = 0
    d_model: int = 256
    num_heads: int = 4
    num_layers: int = 3
    mlp_dim: int = 256
    use_fourier_features: bool = False
    fourier_feature_dim: int = 64
    future_flow_head_source: str = "cls"
    timestep_conditioning_mode: str = "token"
    use_cls_token: bool = True
    mlp_state_include_actor_features: bool = False
    mlp_condition_include_actor_features: bool = True
    mlp_dropout_rate: float = 0.0

    def setup(self) -> None:
        if self.use_fourier_features:
            self.ff = FourierFeatures(self.fourier_feature_dim)

    @nn.compact
    def __call__(
        self,
        actor_features,
        action_chunk,
        force_curr_embed,
        times=None,
        future_flow_x=None,
        future_flow_t=None,
        train: bool = False,
    ):
        if actor_features.ndim == 1:
            actor_features = actor_features[None, ...]
        if force_curr_embed.ndim == 1:
            force_curr_embed = force_curr_embed[None, ...]
        if action_chunk.ndim == 2:
            action_chunk = action_chunk[:, None, ...]
        if future_flow_x is not None and future_flow_x.ndim == 1:
            future_flow_x = future_flow_x[None, ...]
        future_flow_is_stepwise = future_flow_x is not None and future_flow_x.ndim == 3

        batch_size = action_chunk.shape[0]
        horizon = action_chunk.shape[1]

        timestep_mode = str(self.timestep_conditioning_mode).lower()
        if timestep_mode in ("default", "tokens"):
            timestep_mode = "token"
        if timestep_mode in ("dit", "adaln", "adaln_zero", "dit-adaln"):
            timestep_mode = "dit_adaln"
        if timestep_mode in (
            "mlp",
            "mlp_adaln",
            "adaln_mlp",
            "actor_mlp",
            "actor_like",
            "actor-like",
        ):
            timestep_mode = "mlp_adaln"
        if timestep_mode not in ("token", "dit_adaln", "mlp_adaln"):
            raise ValueError(
                f"Unknown predictor timestep_conditioning_mode '{self.timestep_conditioning_mode}'. "
                "Expected 'token', 'dit_adaln', or 'mlp_adaln'."
            )

        mlp_dropout_rate = float(self.mlp_dropout_rate)

        def maybe_mlp_dropout(x, name):
            if mlp_dropout_rate <= 0.0:
                return x
            return nn.Dropout(rate=mlp_dropout_rate, name=name)(
                x,
                deterministic=not train,
            )

        if timestep_mode == "mlp_adaln":
            cond_inputs = []
            if self.mlp_condition_include_actor_features:
                obs_cond = nn.Dense(self.d_model, name="mlp_obs_proj")(actor_features)
                obs_cond = nn.LayerNorm(name="mlp_obs_norm")(obs_cond)
                cond_inputs.append(obs_cond)

            force_cond = nn.Dense(self.d_model, name="mlp_force_proj")(force_curr_embed)
            force_cond = nn.LayerNorm(name="mlp_force_norm")(force_cond)
            cond_inputs.append(force_cond)

            action_flat = jnp.reshape(action_chunk, (batch_size, -1))
            action_cond = MLP(
                (self.d_model, self.d_model),
                activate_final=True,
                name="mlp_action_condition_mlp",
            )(action_flat)
            action_cond = nn.LayerNorm(name="mlp_action_norm")(action_cond)
            cond_inputs.append(action_cond)

            if times is not None:
                if times.ndim == 0:
                    times = times[None, None]
                elif times.ndim == 1:
                    times = times[:, None]
                if self.use_fourier_features:
                    times = self.ff(times)
                time_cond = nn.Dense(self.d_model, name="mlp_action_time_proj")(times)
                time_cond = nn.LayerNorm(name="mlp_action_time_norm")(time_cond)
                cond_inputs.append(time_cond)

            if future_flow_t is not None:
                if future_flow_t.ndim == 0:
                    future_flow_t = future_flow_t[None, None]
                elif future_flow_t.ndim == 1:
                    future_flow_t = future_flow_t[:, None]
                if future_flow_t.ndim == 3:
                    future_flow_t = jnp.mean(future_flow_t, axis=1)
                if self.use_fourier_features:
                    future_flow_t = self.ff(future_flow_t)
                ft_time_cond = nn.Dense(self.d_model, name="mlp_future_flow_time_proj")(future_flow_t)
                ft_time_cond = nn.LayerNorm(name="mlp_future_flow_time_norm")(ft_time_cond)
                cond_inputs.append(ft_time_cond)

            cond = jnp.concatenate(cond_inputs, axis=-1)
            cond = MLP(
                (self.mlp_dim, self.d_model),
                activate_final=True,
                name="mlp_adaln_cond_mlp",
            )(cond)
            cond = maybe_mlp_dropout(cond, "mlp_cond_dropout")

            if future_flow_x is None:
                state_dim = self.future_flow_gate_dim if self.future_flow_gate_dim > 0 else self.latent_dim
                future_flow_x = jnp.zeros((batch_size, state_dim), dtype=action_chunk.dtype)

            state_input = future_flow_x
            if self.mlp_state_include_actor_features:
                if state_input.ndim == 3:
                    actor_state_features = jnp.broadcast_to(
                        actor_features[:, None, :],
                        (*state_input.shape[:-1], actor_features.shape[-1]),
                    )
                else:
                    actor_state_features = actor_features
                state_input = jnp.concatenate([state_input, actor_state_features], axis=-1)

            state = nn.Dense(self.d_model, name="mlp_state_proj")(state_input)
            state = nn.LayerNorm(name="mlp_state_norm")(state)
            state = maybe_mlp_dropout(state, "mlp_state_input_dropout")
            if state.ndim == 3:
                cond_for_blocks = jnp.broadcast_to(
                    cond[:, None, :],
                    (*state.shape[:-1], cond.shape[-1]),
                )
            else:
                cond_for_blocks = cond

            for i in range(self.num_layers):
                state = AdaLNResidualBlock(
                    hidden_dim=self.d_model,
                    name=f"mlp_adaln_block_{i}",
                )(state, cond_for_blocks)
                state = maybe_mlp_dropout(state, f"mlp_adaln_block_{i}_dropout")

            if state.ndim == 3:
                global_feat = jnp.mean(state, axis=1)
            else:
                global_feat = state
            global_feat = nn.LayerNorm(name="mlp_global_norm")(global_feat)
            global_feat = nn.gelu(nn.Dense(self.d_model, name="mlp_global_proj")(global_feat))
            global_feat = maybe_mlp_dropout(global_feat, "mlp_global_dropout")

            pred_force_embed = nn.Dense(self.latent_dim, name="future_force_head")(global_feat)
            phase_logits = nn.Dense(self.num_phases, name="phase_head")(global_feat)
            future_flow_gate = None
            if self.future_flow_gate_dim > 0:
                future_flow_state = nn.LayerNorm(name="mlp_future_flow_head_norm")(state)
                future_flow_state = nn.gelu(
                    nn.Dense(self.d_model, name="mlp_future_flow_head_proj")(future_flow_state)
                )
                future_flow_state = maybe_mlp_dropout(
                    future_flow_state,
                    "mlp_future_flow_head_dropout",
                )
                future_flow_gate = nn.Dense(
                    self.future_flow_gate_dim,
                    name="future_flow_vector_head",
                )(future_flow_state)

            return pred_force_embed, phase_logits, future_flow_gate

        obs_token = nn.Dense(self.d_model, name="obs_proj")(actor_features)[:, None, :]
        obs_token = nn.LayerNorm(name="obs_norm")(obs_token)

        force_token = nn.Dense(self.d_model, name="force_proj")(force_curr_embed)[:, None, :]
        force_token = nn.LayerNorm(name="force_norm")(force_token)

        tokens = []
        if self.use_cls_token:
            cls_token = self.param(
                "cls_token",
                nn.initializers.normal(0.02),
                (1, 1, self.d_model),
            )
            cls_tokens = jnp.broadcast_to(cls_token, (batch_size, 1, self.d_model))
            tokens.append(cls_tokens)
        tokens.extend([obs_token, force_token])
        future_flow_token_index = None
        dit_time_parts = []

        if times is not None:
            if times.ndim == 0:
                times = times[None, None]
            elif times.ndim == 1:
                times = times[:, None]
            if self.use_fourier_features:
                times = self.ff(times)
            if timestep_mode == "token":
                time_token = nn.Dense(self.d_model, name="time_proj")(times)[:, None, :]
                time_token = nn.LayerNorm(name="time_norm")(time_token)
                tokens.append(time_token)
            else:
                dit_time_parts.append(times)

        future_flow_token_count = 0
        if self.future_flow_gate_dim > 0 and future_flow_x is not None:
            flow_inputs = [future_flow_x]
            if future_flow_t is not None:
                if future_flow_t.ndim == 0:
                    future_flow_t = future_flow_t[None, None]
                elif future_flow_t.ndim == 1:
                    future_flow_t = future_flow_t[:, None]
                if future_flow_is_stepwise and future_flow_t.ndim == 2:
                    future_flow_t = jnp.broadcast_to(
                        future_flow_t[:, None, :],
                        (*future_flow_x.shape[:-1], future_flow_t.shape[-1]),
                    )
                if self.use_fourier_features:
                    future_flow_t = self.ff(future_flow_t)
                if timestep_mode == "token":
                    flow_inputs.append(future_flow_t)
                else:
                    dit_time_parts.append(
                        jnp.mean(future_flow_t, axis=1) if future_flow_t.ndim == 3 else future_flow_t
                    )
            flow_token = nn.Dense(self.d_model, name="future_flow_proj")(
                jnp.concatenate(flow_inputs, axis=-1)
            )
            if flow_token.ndim == 2:
                flow_token = flow_token[:, None, :]
            flow_token = nn.LayerNorm(name="future_flow_norm")(flow_token)
            future_flow_token_index = len(tokens)
            future_flow_token_count = flow_token.shape[1]
            tokens.append(flow_token)

        action_tokens = nn.Dense(self.d_model, name="action_proj")(action_chunk)
        pos_emb = self.param(
            "pos_emb",
            nn.initializers.normal(0.02),
            (1, horizon, self.d_model),
        )
        action_tokens = nn.LayerNorm(name="action_norm")(action_tokens + pos_emb)
        tokens.append(action_tokens)

        seq = jnp.concatenate(tokens, axis=1)

        if timestep_mode == "dit_adaln":
            if dit_time_parts:
                dit_time_cond = jnp.concatenate(dit_time_parts, axis=-1)
            else:
                dit_time_cond = jnp.zeros((batch_size, 1), dtype=seq.dtype)
            dit_time_cond = nn.Dense(self.d_model, name="dit_time_cond_proj")(dit_time_cond)
            dit_time_cond = nn.gelu(dit_time_cond)
            dit_time_cond = nn.Dense(self.d_model, name="dit_time_cond_mlp")(dit_time_cond)

        for i in range(self.num_layers):
            if timestep_mode == "dit_adaln":
                seq = AdaLNTransformerBlock(
                    num_heads=self.num_heads,
                    qkv_features=self.d_model // self.num_heads,
                    mlp_dim=self.mlp_dim,
                    name=f"predictor_block_{i}",
                )(seq, dit_time_cond)
            else:
                seq = TransformerBlock(
                    num_heads=self.num_heads,
                    qkv_features=self.d_model // self.num_heads,
                    mlp_dim=self.mlp_dim,
                    name=f"predictor_block_{i}",
                )(seq)

        if self.use_cls_token:
            global_feat = seq[:, 0, :]
        elif future_flow_token_index is not None:
            global_feat = seq[:, future_flow_token_index, :]
        else:
            global_feat = jnp.mean(seq, axis=1)
        global_feat = nn.LayerNorm(name="global_norm")(global_feat)
        global_feat = nn.gelu(nn.Dense(self.d_model, name="global_proj")(global_feat))

        pred_force_embed = nn.Dense(self.latent_dim, name="future_force_head")(global_feat)
        phase_logits = nn.Dense(self.num_phases, name="phase_head")(global_feat)
        future_flow_gate = None
        if self.future_flow_gate_dim > 0 and future_flow_x is not None:
            head_source = str(self.future_flow_head_source)
            if head_source in ("cls", "global"):
                if not self.use_cls_token:
                    raise ValueError(
                        "future_flow_head_source='cls' requires use_cls_token=True. "
                        "Use 'future_flow_token' for CLS-free DiT-style prediction."
                    )
                future_flow_feat = global_feat
            elif head_source in ("future_flow_token", "flow_token", "token"):
                if future_flow_token_index is None:
                    raise ValueError(
                        "future_flow_head_source='future_flow_token' requires "
                        "future_flow_x to be provided."
                    )
                if future_flow_token_count > 1:
                    future_flow_feat = seq[
                        :, future_flow_token_index : future_flow_token_index + future_flow_token_count, :
                    ]
                else:
                    future_flow_feat = seq[:, future_flow_token_index, :]
                future_flow_feat = nn.LayerNorm(name="future_flow_head_norm")(future_flow_feat)
                future_flow_feat = nn.gelu(
                    nn.Dense(self.d_model, name="future_flow_head_proj")(future_flow_feat)
                )
            else:
                raise ValueError(
                    f"Unknown future_flow_head_source '{self.future_flow_head_source}'. "
                    "Expected 'cls' or 'future_flow_token'."
                )
            future_flow_gate = nn.Dense(
                self.future_flow_gate_dim,
                name="future_flow_vector_head",
            )(future_flow_feat)

        return pred_force_embed, phase_logits, future_flow_gate


class PredictivePhaseGatedAdaLNActorVectorField(nn.Module):
    """AdaLN flow actor with phase-aware expert routing driven by predicted contact."""

    hidden_dims: Sequence[int]
    action_dim: int
    num_phases: int = 3
    layer_norm: bool = False
    use_fourier_features: bool = False
    fourier_feature_dim: int = 64
    conditioning_hidden_dims: Sequence[int] = (256, 256)
    router_temperature: float = 1.0
    use_phase_moe: bool = True
    actor_force_pred_dim: int = 0
    future_flow_gate_conditioning_mode: str = "concat"
    future_flow_gate_gate_hidden_dim: int = 128
    future_flow_gate_gate_init_bias: float = 0.0
    mlp_dropout_rate: float = 0.0

    def setup(self) -> None:
        if self.use_fourier_features:
            self.ff = FourierFeatures(self.fourier_feature_dim)

    @nn.compact
    def __call__(
        self,
        actor_features,
        actions,
        times=None,
        force_embed=None,
        predicted_force_embed=None,
        phase_logits=None,
        future_flow_gate_embed=None,
        future_flow_gate_time=None,
        return_phase_probs=False,
        return_actor_force_pred=False,
        return_expert_contributions=False,
        train: bool = False,
    ):
        mlp_dropout_rate = float(self.mlp_dropout_rate)

        def maybe_mlp_dropout(x, name):
            if mlp_dropout_rate <= 0.0:
                return x
            return nn.Dropout(rate=mlp_dropout_rate, name=name)(
                x,
                deterministic=not train,
            )

        cond_inputs = []
        if force_embed is not None:
            cond_inputs.append(force_embed)
        if predicted_force_embed is not None:
            cond_inputs.append(predicted_force_embed)
        if times is not None:
            if self.use_fourier_features:
                times = self.ff(times)
            cond_inputs.append(times)
        if future_flow_gate_time is not None:
            # Batched calls pass (B, 1), while module init may pass an
            # unbatched scalar-like vector (1,). Keep the unbatched path rank-1
            # so it can concatenate with the other unbatched conditioning
            # vectors.
            if future_flow_gate_time.ndim == 1 and actions.ndim != 1:
                future_flow_gate_time = future_flow_gate_time[:, None]
            if future_flow_gate_time.ndim == 3:
                future_flow_gate_time = jnp.mean(future_flow_gate_time, axis=1)
            if self.use_fourier_features:
                future_flow_gate_time = self.ff(future_flow_gate_time)
            cond_inputs.append(future_flow_gate_time)

        future_mode = str(self.future_flow_gate_conditioning_mode).lower()
        if future_mode in ("default", "input"):
            future_mode = "concat"
        if future_mode in ("zero", "adaln_zero", "zero_init", "zero-init"):
            future_mode = "zero_residual"
        if future_mode not in ("concat", "zero_residual", "learned_gate"):
            raise ValueError(
                f"Unknown future_flow_gate_conditioning_mode '{self.future_flow_gate_conditioning_mode}'. "
                "Expected 'concat', 'zero_residual', or 'learned_gate'."
            )

        raw_future_flow_gate_embed = future_flow_gate_embed
        router_future_flow_gate_embed = future_flow_gate_embed
        future_flow_gate_for_concat = None
        if raw_future_flow_gate_embed is not None:
            if future_mode == "concat":
                future_flow_gate_for_concat = raw_future_flow_gate_embed
                router_future_flow_gate_embed = raw_future_flow_gate_embed
            elif future_mode == "learned_gate":
                gate_inputs = list(cond_inputs) + [raw_future_flow_gate_embed]
                gate_context = jnp.concatenate(gate_inputs, axis=-1)
                gate_hidden_dim = max(1, int(self.future_flow_gate_gate_hidden_dim))
                gate_hidden = nn.gelu(
                    nn.Dense(gate_hidden_dim, name="future_flow_learned_gate_hidden")(gate_context)
                )
                gate_logits = nn.Dense(
                    raw_future_flow_gate_embed.shape[-1],
                    kernel_init=nn.initializers.zeros,
                    bias_init=nn.initializers.constant(self.future_flow_gate_gate_init_bias),
                    name="future_flow_learned_gate_logits",
                )(gate_hidden)
                gate = nn.sigmoid(gate_logits)
                future_flow_gate_for_concat = raw_future_flow_gate_embed * gate
                router_future_flow_gate_embed = future_flow_gate_for_concat
            else:
                # zero_residual keeps the raw predicted tactile signal out of
                # the base conditioning vector/router, then injects it through a
                # zero-initialized residual branch after cond_mlp. This mirrors
                # adaLN-Zero/zero-conv style conditioning: initially no effect,
                # then the model learns how strongly to use the new condition.
                router_future_flow_gate_embed = None

        if future_flow_gate_for_concat is not None:
            cond_inputs.append(future_flow_gate_for_concat)

        if not cond_inputs:
            if raw_future_flow_gate_embed is not None and future_mode == "zero_residual":
                cond_inputs.append(jnp.zeros_like(raw_future_flow_gate_embed))
            else:
                raise ValueError("PredictivePhaseGatedAdaLNActorVectorField requires conditioning inputs.")

        x = jnp.concatenate([actor_features, actions], axis=-1)
        cond_hidden_dims = self.conditioning_hidden_dims or (self.hidden_dims[0],)
        cond = jnp.concatenate(cond_inputs, axis=-1)
        cond = MLP(cond_hidden_dims, activate_final=True, layer_norm=self.layer_norm, name="cond_mlp")(cond)
        cond = maybe_mlp_dropout(cond, "actor_cond_mlp_dropout")

        if raw_future_flow_gate_embed is not None and future_mode == "zero_residual":
            future_residual_input = jnp.concatenate([raw_future_flow_gate_embed, cond], axis=-1)
            future_residual = nn.gelu(
                nn.Dense(cond.shape[-1], name="future_flow_zero_residual_hidden")(future_residual_input)
            )
            future_residual = maybe_mlp_dropout(
                future_residual,
                "future_flow_zero_residual_dropout",
            )
            future_residual = nn.Dense(
                cond.shape[-1],
                kernel_init=nn.initializers.zeros,
                bias_init=nn.initializers.zeros,
                name="future_flow_zero_residual_proj",
            )(future_residual)
            cond = cond + future_residual

        if not self.use_phase_moe:
            for i, hidden_dim in enumerate(self.hidden_dims):
                x = AdaLNResidualBlock(hidden_dim=hidden_dim, name=f"single_block_{i}")(x, cond)
                x = maybe_mlp_dropout(x, f"single_block_{i}_dropout")

            shift, scale = jnp.split(
                nn.Dense(
                    2 * x.shape[-1],
                    kernel_init=nn.initializers.zeros,
                    name="single_final_modulation",
                )(cond),
                2,
                axis=-1,
            )
            h = nn.LayerNorm(
                use_scale=False,
                use_bias=False,
                name="single_final_norm",
            )(x)
            h = h * (1.0 + scale) + shift
            h = nn.gelu(h)
            h = maybe_mlp_dropout(h, "single_final_dropout")
            pred = nn.Dense(
                self.action_dim,
                kernel_init=default_init(1e-2),
                name="single_out_proj",
            )(h)
            actor_force_pred = None
            if self.actor_force_pred_dim > 0:
                actor_force_pred = nn.Dense(
                    self.actor_force_pred_dim,
                    kernel_init=default_init(1e-2),
                    name="single_actor_force_pred_head",
                )(h)

            if return_phase_probs:
                phase_probs = jnp.full(
                    (*pred.shape[:-1], self.num_phases),
                    1.0 / float(self.num_phases),
                    dtype=pred.dtype,
                )
                if return_expert_contributions:
                    expert_contributions = pred[..., None, :] * phase_probs[..., :, None]
                    if return_actor_force_pred:
                        return pred, phase_probs, actor_force_pred, expert_contributions
                    return pred, phase_probs, expert_contributions
                if return_actor_force_pred:
                    return pred, phase_probs, actor_force_pred
                return pred, phase_probs
            if return_actor_force_pred:
                return pred, actor_force_pred
            return pred

        router_inputs = [cond]
        if phase_logits is not None:
            router_inputs.append(phase_logits)
        if router_future_flow_gate_embed is not None:
            router_inputs.append(router_future_flow_gate_embed)
        router_hidden = jnp.concatenate(router_inputs, axis=-1)
        router_hidden = nn.gelu(nn.Dense(cond.shape[-1], name="router_hidden")(router_hidden))
        router_hidden = maybe_mlp_dropout(router_hidden, "router_hidden_dropout")
        router_logits = nn.Dense(
            self.num_phases,
            kernel_init=nn.initializers.zeros,
            name="router_logits",
        )(router_hidden)
        if phase_logits is not None:
            router_logits = router_logits + phase_logits

        phase_probs = nn.softmax(router_logits / self.router_temperature, axis=-1)
        phase_ids = jnp.arange(self.num_phases)
        phase_embeds = nn.Embed(
            num_embeddings=self.num_phases,
            features=cond.shape[-1],
            name="phase_embedding",
        )(phase_ids)

        for i, hidden_dim in enumerate(self.hidden_dims):
            expert_outputs = []
            for phase_idx in range(self.num_phases):
                expert_outputs.append(
                    AdaLNResidualBlock(hidden_dim=hidden_dim, name=f"phase_{phase_idx}_block_{i}")(
                        x,
                        cond + phase_embeds[phase_idx],
                    )
                )
            x = jnp.sum(jnp.stack(expert_outputs, axis=-2) * phase_probs[..., :, None], axis=-2)
            x = maybe_mlp_dropout(x, f"phase_moe_block_{i}_dropout")

        outputs = []
        for phase_idx in range(self.num_phases):
            phase_cond = cond + phase_embeds[phase_idx]
            shift, scale = jnp.split(
                nn.Dense(
                    2 * x.shape[-1],
                    kernel_init=nn.initializers.zeros,
                    name=f"final_modulation_{phase_idx}",
                )(phase_cond),
                2,
                axis=-1,
            )
            h = nn.LayerNorm(
                use_scale=False,
                use_bias=False,
                name=f"final_norm_{phase_idx}",
            )(x)
            h = h * (1.0 + scale) + shift
            h = nn.gelu(h)
            h = maybe_mlp_dropout(h, f"final_hidden_{phase_idx}_dropout")
            outputs.append(
                nn.Dense(
                    self.action_dim,
                    kernel_init=default_init(1e-2),
                    name=f"out_proj_{phase_idx}",
                )(h)
            )

        outputs = jnp.stack(outputs, axis=-2)
        expert_contributions = outputs * phase_probs[..., :, None]
        pred = jnp.sum(expert_contributions, axis=-2)
        actor_force_pred = None
        if self.actor_force_pred_dim > 0:
            aux_h = jnp.concatenate([x, cond], axis=-1)
            aux_h = nn.gelu(
                nn.Dense(self.hidden_dims[-1], name="actor_force_pred_hidden")(aux_h)
            )
            aux_h = maybe_mlp_dropout(aux_h, "actor_force_pred_hidden_dropout")
            actor_force_pred = nn.Dense(
                self.actor_force_pred_dim,
                kernel_init=default_init(1e-2),
                name="actor_force_pred_head",
            )(aux_h)

        if return_phase_probs:
            if return_expert_contributions:
                if return_actor_force_pred:
                    return pred, phase_probs, actor_force_pred, expert_contributions
                return pred, phase_probs, expert_contributions
            if return_actor_force_pred:
                return pred, phase_probs, actor_force_pred
            return pred, phase_probs
        if return_actor_force_pred:
            return pred, actor_force_pred
        return pred
    
class ForceActorVectorField(nn.Module):
    """Actor vector field network for flow matching.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        action_dim: Action dimension.
        layer_norm: Whether to apply layer normalization.
        encoder: Optional encoder module to encode the inputs.
    """

    hidden_dims: Sequence[int]
    action_dim: int
    layer_norm: bool = False
    encoder: nn.Module = None
    use_fourier_features: bool = False
    fourier_feature_dim: int = 64

    def setup(self) -> None:
        self.mlp = MLP((*self.hidden_dims, self.action_dim), activate_final=False, layer_norm=self.layer_norm)
        if self.use_fourier_features:
            self.ff = FourierFeatures(self.fourier_feature_dim)

    @nn.compact
    def __call__(self, observations, force_embed, actions, times=None, is_encoded=False, base_actions=None):
        """Return the vectors at the given states, actions, and times (optional).

        Args:
            observations: Observations.
            actions: Actions.
            times: Times (optional).
            is_encoded: Whether the observations are already encoded.
        """
        if not is_encoded and self.encoder is not None:
            observations = self.encoder(observations, actions=base_actions)
        if times is None:
            inputs = jnp.concatenate([observations, actions], axis=-1)
        else:
            if self.use_fourier_features:
                times = self.ff(times)
            inputs = jnp.concatenate([observations, force_embed, actions, times], axis=-1)

        v = self.mlp(inputs)

        return v


def _coerce_temporal_encoder_input(observations, dict_error_message):
    if hasattr(observations, "keys"):
        if "force_history" in observations:
            sequence = observations["force_history"]
        elif "ft_history" in observations:
            sequence = observations["ft_history"]
        else:
            raise KeyError(dict_error_message)
    else:
        sequence = observations

    squeeze_batch = False
    if sequence.ndim == 2:
        sequence = jnp.expand_dims(sequence, axis=0)
        squeeze_batch = True

    if sequence.ndim == 4:
        batch_size, horizon, time_steps, channels = sequence.shape
        sequence = sequence.reshape(batch_size, horizon * time_steps, channels)

    return jnp.asarray(sequence), squeeze_batch


def _coerce_hierarchical_temporal_encoder_input(observations, dict_error_message):
    source_is_dict = hasattr(observations, "keys")
    if source_is_dict:
        if "force_history" in observations:
            sequence = observations["force_history"]
        elif "ft_history" in observations:
            sequence = observations["ft_history"]
        else:
            raise KeyError(dict_error_message)
    else:
        sequence = observations

    squeeze_batch = False
    if sequence.ndim == 2:
        if source_is_dict:
            sequence = sequence[None, None, ...]
        else:
            sequence = sequence[None, :, None, :]
        squeeze_batch = True
    elif sequence.ndim == 3:
        if source_is_dict:
            sequence = sequence[None, ...]
            squeeze_batch = True
        else:
            sequence = sequence[:, :, None, :]
    elif sequence.ndim != 4:
        raise ValueError(
            "Hierarchical temporal encoder expected a 2D, 3D, or 4D sequence. "
            f"Received shape {sequence.shape}."
        )

    return jnp.asarray(sequence), squeeze_batch


def _pool_sequence_features(sequence, pool_mode="mean"):
    if pool_mode == "mean":
        return jnp.mean(sequence, axis=1)
    if pool_mode == "mean_max_last":
        return jnp.concatenate(
            [
                jnp.mean(sequence, axis=1),
                jnp.max(sequence, axis=1),
                sequence[:, -1, :],
            ],
            axis=-1,
        )
    raise ValueError(f"Unknown pool_mode '{pool_mode}'.")


class ForceEncoder(nn.Module):
    """
    1D CNN that compresses K-step force/torque history into one interaction embedding.
    """
    latent_dim: int = 128
    cnn_features: Sequence[int] = (64, 128, 128)

    @nn.compact
    def __call__(self, observations):
        force_history, squeeze_batch = _coerce_temporal_encoder_input(
            observations,
            "ForceEncoder expected 'force_history' or 'ft_history' in observations.",
        )

        x = nn.Dense(32)(force_history)
        x = nn.swish(x)

        # 1D CNN blocks with residual connections.
        for feat in self.cnn_features:
            residual = nn.Dense(feat)(x) if x.shape[-1] != feat else x
            
            x = nn.Conv(features=feat, kernel_size=(3,), padding='SAME')(x)
            x = nn.LayerNorm()(x)
            x = nn.swish(x)
            
            x = x + residual

        # Global average pooling over time.
        # (Batch, Horizon, 128) -> (Batch, 128)
        x = jnp.mean(x, axis=1)

        # Final embedding projection.
        x = nn.Dense(self.latent_dim)(x)

        if squeeze_batch:
            x = jnp.squeeze(x, axis=0)
        
        return x


class ForceEncoderBetterPooling(nn.Module):
    """1D-CNN encoder with richer temporal pooling."""

    latent_dim: int = 128
    cnn_features: Sequence[int] = (64, 128, 128)

    @nn.compact
    def __call__(self, observations):
        sequence, squeeze_batch = _coerce_temporal_encoder_input(
            observations,
            "ForceEncoderBetterPooling expected 'force_history' or 'ft_history' in observations.",
        )

        x = nn.Dense(32)(sequence)
        x = nn.swish(x)

        for feat in self.cnn_features:
            residual = nn.Dense(feat)(x) if x.shape[-1] != feat else x
            x = nn.Conv(features=feat, kernel_size=(3,), padding='SAME')(x)
            x = nn.LayerNorm()(x)
            x = nn.swish(x)
            x = x + residual

        x = _pool_sequence_features(x, pool_mode="mean_max_last")
        x = nn.Dense(self.latent_dim)(x)

        if squeeze_batch:
            x = jnp.squeeze(x, axis=0)

        return x


class TemporalTCNResidualBlock(nn.Module):
    features: int
    kernel_size: int = 3
    dilation: int = 1

    @nn.compact
    def __call__(self, x):
        residual = nn.Dense(self.features)(x) if x.shape[-1] != self.features else x

        h = nn.Conv(
            features=self.features,
            kernel_size=(self.kernel_size,),
            padding='SAME',
            kernel_dilation=(self.dilation,),
        )(x)
        h = nn.LayerNorm()(h)
        h = nn.swish(h)
        h = nn.Conv(
            features=self.features,
            kernel_size=(self.kernel_size,),
            padding='SAME',
            kernel_dilation=(self.dilation,),
            kernel_init=default_init(1e-2),
        )(h)
        h = nn.LayerNorm()(h)

        return nn.swish(residual + h)


class TemporalTCNEncoder(nn.Module):
    """Dilated temporal convolution encoder."""

    latent_dim: int = 128
    tcn_features: Sequence[int] = (64, 128, 128)
    dilations: Sequence[int] = (1, 2, 4)
    kernel_size: int = 3

    @nn.compact
    def __call__(self, observations):
        sequence, squeeze_batch = _coerce_temporal_encoder_input(
            observations,
            "TemporalTCNEncoder expected 'force_history' or 'ft_history' in observations.",
        )

        x = nn.Dense(self.tcn_features[0])(sequence)
        x = nn.swish(x)

        for block_idx, feat in enumerate(self.tcn_features):
            dilation = self.dilations[min(block_idx, len(self.dilations) - 1)]
            x = TemporalTCNResidualBlock(
                features=feat,
                kernel_size=self.kernel_size,
                dilation=dilation,
                name=f"tcn_block_{block_idx}",
            )(x)

        x = _pool_sequence_features(x, pool_mode="mean_max_last")
        x = nn.Dense(self.latent_dim)(x)

        if squeeze_batch:
            x = jnp.squeeze(x, axis=0)

        return x


class TemporalGRUEncoder(nn.Module):
    """Compact GRU-style sequence encoder."""

    latent_dim: int = 128
    hidden_dim: int = 128

    @nn.compact
    def __call__(self, observations):
        sequence, squeeze_batch = _coerce_temporal_encoder_input(
            observations,
            "TemporalGRUEncoder expected 'force_history' or 'ft_history' in observations.",
        )

        x = nn.Dense(self.hidden_dim)(sequence)
        x = nn.swish(x)

        update_x = nn.Dense(self.hidden_dim, name="update_x")
        update_h = nn.Dense(self.hidden_dim, use_bias=False, name="update_h")
        reset_x = nn.Dense(self.hidden_dim, name="reset_x")
        reset_h = nn.Dense(self.hidden_dim, use_bias=False, name="reset_h")
        cand_x = nn.Dense(self.hidden_dim, name="cand_x")
        cand_h = nn.Dense(self.hidden_dim, use_bias=False, name="cand_h")

        hidden = jnp.zeros((x.shape[0], self.hidden_dim), dtype=x.dtype)
        hidden_history = []
        for step_idx in range(x.shape[1]):
            x_t = x[:, step_idx, :]
            update_gate = nn.sigmoid(update_x(x_t) + update_h(hidden))
            reset_gate = nn.sigmoid(reset_x(x_t) + reset_h(hidden))
            candidate = jnp.tanh(cand_x(x_t) + cand_h(reset_gate * hidden))
            hidden = (1.0 - update_gate) * candidate + update_gate * hidden
            hidden_history.append(hidden)

        hidden_sequence = jnp.stack(hidden_history, axis=1)
        pooled = jnp.concatenate([hidden, jnp.mean(hidden_sequence, axis=1)], axis=-1)
        x = nn.Dense(self.latent_dim)(pooled)

        if squeeze_batch:
            x = jnp.squeeze(x, axis=0)

        return x


class TemporalGRULastEncoder(nn.Module):
    """GRU-style sequence encoder using only the final hidden state."""

    latent_dim: int = 128
    hidden_dim: int = 128

    @nn.compact
    def __call__(self, observations):
        sequence, squeeze_batch = _coerce_temporal_encoder_input(
            observations,
            "TemporalGRULastEncoder expected 'force_history' or 'ft_history' in observations.",
        )

        x = nn.Dense(self.hidden_dim)(sequence)
        x = nn.swish(x)

        update_x = nn.Dense(self.hidden_dim, name="update_x")
        update_h = nn.Dense(self.hidden_dim, use_bias=False, name="update_h")
        reset_x = nn.Dense(self.hidden_dim, name="reset_x")
        reset_h = nn.Dense(self.hidden_dim, use_bias=False, name="reset_h")
        cand_x = nn.Dense(self.hidden_dim, name="cand_x")
        cand_h = nn.Dense(self.hidden_dim, use_bias=False, name="cand_h")

        hidden = jnp.zeros((x.shape[0], self.hidden_dim), dtype=x.dtype)
        for step_idx in range(x.shape[1]):
            x_t = x[:, step_idx, :]
            update_gate = nn.sigmoid(update_x(x_t) + update_h(hidden))
            reset_gate = nn.sigmoid(reset_x(x_t) + reset_h(hidden))
            candidate = jnp.tanh(cand_x(x_t) + cand_h(reset_gate * hidden))
            hidden = (1.0 - update_gate) * candidate + update_gate * hidden

        x = nn.Dense(self.latent_dim)(hidden)

        if squeeze_batch:
            x = jnp.squeeze(x, axis=0)

        return x


class TemporalMLPEncoder(nn.Module):
    """Flattened-history MLP encoder for short temporal windows."""

    latent_dim: int = 128
    hidden_dims: Sequence[int] = (256, 256)

    @nn.compact
    def __call__(self, observations):
        sequence, squeeze_batch = _coerce_temporal_encoder_input(
            observations,
            "TemporalMLPEncoder expected 'force_history' or 'ft_history' in observations.",
        )

        x = sequence.reshape((sequence.shape[0], -1))
        x = MLP((*self.hidden_dims, self.latent_dim), activate_final=False, layer_norm=True)(x)

        if squeeze_batch:
            x = jnp.squeeze(x, axis=0)

        return x


class TemporalAttentionPooling(nn.Module):
    """Learned attention pooling over a temporal hidden-state sequence."""

    hidden_dim: int = 128

    @nn.compact
    def __call__(self, hidden_sequence):
        scores = nn.Dense(self.hidden_dim, name="attn_hidden")(hidden_sequence)
        scores = nn.tanh(scores)
        scores = nn.Dense(1, name="attn_score")(scores)
        weights = nn.softmax(scores, axis=1)
        return jnp.sum(hidden_sequence * weights, axis=1)


class GRUSequenceSummary(nn.Module):
    """GRU-style sequence encoder with selectable summary pooling."""

    hidden_dim: int = 128
    summary_mode: str = "last"
    attention_hidden_dim: int = 128

    @nn.compact
    def __call__(self, sequence):
        x = nn.Dense(self.hidden_dim, name="input_proj")(sequence)
        x = nn.swish(x)

        update_x = nn.Dense(self.hidden_dim, name="update_x")
        update_h = nn.Dense(self.hidden_dim, use_bias=False, name="update_h")
        reset_x = nn.Dense(self.hidden_dim, name="reset_x")
        reset_h = nn.Dense(self.hidden_dim, use_bias=False, name="reset_h")
        cand_x = nn.Dense(self.hidden_dim, name="cand_x")
        cand_h = nn.Dense(self.hidden_dim, use_bias=False, name="cand_h")

        hidden = jnp.zeros((x.shape[0], self.hidden_dim), dtype=x.dtype)
        hidden_history = []
        for step_idx in range(x.shape[1]):
            x_t = x[:, step_idx, :]
            update_gate = nn.sigmoid(update_x(x_t) + update_h(hidden))
            reset_gate = nn.sigmoid(reset_x(x_t) + reset_h(hidden))
            candidate = jnp.tanh(cand_x(x_t) + cand_h(reset_gate * hidden))
            hidden = (1.0 - update_gate) * candidate + update_gate * hidden
            hidden_history.append(hidden)

        hidden_sequence = jnp.stack(hidden_history, axis=1)

        if self.summary_mode == "last":
            summary = hidden
        elif self.summary_mode == "attention":
            summary = TemporalAttentionPooling(
                hidden_dim=self.attention_hidden_dim,
                name="attention_pool",
            )(hidden_sequence)
        else:
            raise ValueError(
                f"Unknown summary_mode '{self.summary_mode}'. Expected one of ('last', 'attention')."
            )

        return summary, hidden_sequence


class HierarchicalTemporalGRUEncoder(nn.Module):
    """Hierarchical temporal encoder that preserves intra-step FT structure."""

    latent_dim: int = 128
    sample_mlp_dims: Sequence[int] = (64, 64)
    intra_hidden_dim: int = 64
    inter_hidden_dim: int = 128
    summary_mode: str = "last"
    attention_hidden_dim: int = 128

    @nn.compact
    def __call__(self, observations):
        sequence, squeeze_batch = _coerce_hierarchical_temporal_encoder_input(
            observations,
            "HierarchicalTemporalGRUEncoder expected 'force_history' or 'ft_history' in observations.",
        )

        batch_size, history_len, inner_len, channels = sequence.shape
        x = MLP(
            (*self.sample_mlp_dims,),
            activate_final=True,
            layer_norm=True,
            name="sample_mlp",
        )(sequence.reshape(batch_size * history_len * inner_len, channels))
        x = x.reshape(batch_size * history_len, inner_len, -1)

        step_summary, _ = GRUSequenceSummary(
            hidden_dim=self.intra_hidden_dim,
            summary_mode=self.summary_mode,
            attention_hidden_dim=self.attention_hidden_dim,
            name="intra_gru",
        )(x)

        step_summary = step_summary.reshape(batch_size, history_len, -1)
        step_summary = nn.LayerNorm(name="step_summary_norm")(step_summary)

        sequence_summary, _ = GRUSequenceSummary(
            hidden_dim=self.inter_hidden_dim,
            summary_mode=self.summary_mode,
            attention_hidden_dim=self.attention_hidden_dim,
            name="inter_gru",
        )(step_summary)

        output = nn.Dense(self.latent_dim, name="output_proj")(sequence_summary)

        if squeeze_batch:
            output = jnp.squeeze(output, axis=0)

        return output


class HierarchicalFTEncoderLastHidden(HierarchicalTemporalGRUEncoder):
    """Hierarchical GRU encoder using last hidden states for both temporal levels."""

    summary_mode: str = "last"


class HierarchicalFTEncoderAttentionPooling(HierarchicalTemporalGRUEncoder):
    """Hierarchical GRU encoder using attention pooling for both temporal levels."""

    summary_mode: str = "attention"


class ForcePredictor(nn.Module):
    """
    Predicts a future force embedding from visual features and a future action chunk.
    """
    latent_dim: int = 128
    mlp_hidden_dims: Sequence[int] = (512, 512, 256)
    encoder: nn.Module = None

    @nn.compact
    def __call__(self, observations, action_chunk, force_curr_embed, is_encoded=False):
        batch_size = action_chunk.shape[0]
        
        if not is_encoded and self.encoder is not None:
            obs_features = self.encoder(observations)
            obs_features = jax.lax.stop_gradient(obs_features)
        else:
            obs_features = observations 

        # flat_actions = jnp.reshape(action_chunk, (batch_size, -1))
        
        x = jnp.concatenate([obs_features, action_chunk, force_curr_embed], axis=-1)

        for feat in self.mlp_hidden_dims:
            residual = nn.Dense(feat)(x) if x.shape[-1] != feat else x
            
            x = nn.Dense(feat)(x)
            x = nn.LayerNorm()(x)
            x = nn.swish(x)
            
            x = x + residual

        x = nn.Dense(self.latent_dim)(x)
        
        return x

class TransformerBlock(nn.Module):
    num_heads: int = 4
    qkv_features: int = 64
    mlp_dim: int = 256

    @nn.compact
    def __call__(self, x):
        # 1. LayerNorm & Self-Attention
        attn_in = nn.LayerNorm()(x)
        attn_out = nn.MultiHeadDotProductAttention(
            num_heads=self.num_heads,
            qkv_features=self.qkv_features,
            out_features=x.shape[-1]
        )(attn_in, attn_in)
        x = x + attn_out

        # 2. LayerNorm & MLP
        mlp_in = nn.LayerNorm()(x)
        mlp_out = nn.Dense(self.mlp_dim)(mlp_in)
        mlp_out = nn.gelu(mlp_out)
        mlp_out = nn.Dense(x.shape[-1])(mlp_out)
        x = x + mlp_out

        return x

class AdaLNTransformerBlock(nn.Module):
    """DiT-style transformer block with AdaLN-Zero timestep modulation."""

    num_heads: int = 4
    qkv_features: int = 64
    mlp_dim: int = 256

    @nn.compact
    def __call__(self, x, cond):
        hidden_dim = x.shape[-1]
        (
            shift_attn,
            scale_attn,
            gate_attn,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ) = jnp.split(
            nn.Dense(
                6 * hidden_dim,
                kernel_init=nn.initializers.zeros,
                bias_init=nn.initializers.zeros,
                name="adaln_modulation",
            )(cond),
            6,
            axis=-1,
        )

        attn_in = nn.LayerNorm(use_scale=False, use_bias=False, name="attn_norm")(x)
        attn_in = attn_in * (1.0 + scale_attn[:, None, :]) + shift_attn[:, None, :]
        attn_out = nn.MultiHeadDotProductAttention(
            num_heads=self.num_heads,
            qkv_features=self.qkv_features,
            out_features=hidden_dim,
            name="self_attn",
        )(attn_in, attn_in)
        x = x + jnp.tanh(gate_attn)[:, None, :] * attn_out

        mlp_in = nn.LayerNorm(use_scale=False, use_bias=False, name="mlp_norm")(x)
        mlp_in = mlp_in * (1.0 + scale_mlp[:, None, :]) + shift_mlp[:, None, :]
        mlp_out = nn.Dense(self.mlp_dim, name="mlp_fc1")(mlp_in)
        mlp_out = nn.gelu(mlp_out)
        mlp_out = nn.Dense(hidden_dim, name="mlp_fc2")(mlp_out)
        x = x + jnp.tanh(gate_mlp)[:, None, :] * mlp_out

        return x


class ForcePredictor_Transformer(nn.Module):
    """
    Transformer predictor that fuses visual features, current force, and future action tokens using a CLS token.
    """
    latent_dim: int = 128
    d_model: int = 256
    num_heads: int = 4
    num_layers: int = 3
    mlp_dim: int = 256
    encoder: nn.Module = None

    @nn.compact
    def __call__(self, observations, action_chunk, force_curr_embed, is_encoded=False):
        batch_size = action_chunk.shape[0]

        # Visual feature encoding.
        if not is_encoded and self.encoder is not None:
            obs_features = self.encoder(observations)
            obs_features = jax.lax.stop_gradient(obs_features)
        else:
            obs_features = observations 

        if obs_features.ndim == 1:
            obs_features = obs_features[None, ...]         # (1536,) -> (1, 1536)
        if force_curr_embed.ndim == 1:
            force_curr_embed = force_curr_embed[None, ...] # (128,) -> (1, 128)
        if action_chunk.ndim == 2:
            action_chunk = action_chunk[None, ...]         # (14, 1) -> (1, 14, 1)

        cls_token = self.param('cls_token', nn.initializers.normal(0.02), (1, 1, self.d_model))
        # Broadcast to the current batch size: (batch, 1, d_model).
        cls_tokens = jnp.broadcast_to(cls_token, (batch_size, 1, self.d_model))

        # Input tokenization: (B, d_model) -> (B, 1, d_model).
        x_obs = nn.Dense(512)(obs_features)
        x_obs = nn.swish(x_obs)
        x_obs = nn.LayerNorm()(x_obs)
        obs_token = nn.Dense(self.d_model)(x_obs)[:, None, :]
        force_token = nn.Dense(self.d_model)(force_curr_embed)[:, None, :]

        # Action chunk processing.
        if action_chunk.ndim == 2:
            action_chunk = action_chunk[:, None, :] 
        H = action_chunk.shape[1]
        
        action_tokens = nn.Dense(self.d_model)(action_chunk)
        
        pos_emb = self.param('pos_emb', nn.initializers.normal(0.02), (1, H, self.d_model))
        action_tokens = action_tokens + pos_emb

        # Result shape: (batch, 3 + horizon, d_model).
        seq = jnp.concatenate([cls_tokens, obs_token, force_token, action_tokens], axis=1)

        # Transformer layers.
        for _ in range(self.num_layers):
            seq = TransformerBlock(
                num_heads=self.num_heads,
                qkv_features=self.d_model // self.num_heads,
                mlp_dim=self.mlp_dim
            )(seq)

        # Pooling and final prediction.
        # Use the leading CLS token as the pooled sequence summary.
        out_feat = seq[:, 0, :]
        
        x = nn.Dense(self.latent_dim)(out_feat)
        return x
