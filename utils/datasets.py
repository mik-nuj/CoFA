from functools import partial
import time

import jax
import jax.numpy as jnp
import numpy as np
from flax.core.frozen_dict import FrozenDict
import jax.tree_util


def stack_tree_selected_keys(obs_frames, keys_to_stack, axis=-1, keep_policy="last"):
    """
    obs_frames: list of pytrees (dict-like) with same structure.
    keys_to_stack: set/list of top-level keys to stack (e.g., {"image", "wrist_rgb"}).
    axis: concat axis for stacked keys.
    keep_policy: for non-stacked keys, what to return.
        - "last": use last frame (t) for obs, and for next_obs caller should pass last as desired.
        - "first": use first frame.
    """
    keys_to_stack = set(keys_to_stack)

    if keep_policy == "last":
        pick_idx = -1
    elif keep_policy == "first":
        pick_idx = 0
    else:
        raise ValueError(f"Unknown keep_policy: {keep_policy}")

    def _merge(*xs):
        # xs: tuple of dicts, one per frame
        out = {}
        # assume top-level dict keys
        for k in xs[0].keys():
            vals = [x[k] for x in xs]
            if k in keys_to_stack:
                out[k] = np.concatenate(vals, axis=axis)
            else:
                out[k] = vals[pick_idx]
        return out

    return jax.tree_util.tree_map(_merge, *obs_frames)

def stack_tree_last_dim(trees, axis=-1):
    """
    trees: list of pytrees (e.g., dict of arrays). All trees must share the same structure.
    Returns: pytree with leaves concatenated along `axis`.
    """
    return jax.tree_util.tree_map(lambda *xs: np.concatenate(xs, axis=axis), *trees)

def get_size(data):
    """Return the size of the dataset."""
    # sizes = jax.tree_util.tree_map(lambda arr: len(arr), data)
    # return max(jax.tree_util.tree_leaves(sizes))
    # Support nested dictionaries when computing dataset size.
    if isinstance(data, dict):
        sizes = jax.tree_util.tree_map(lambda arr: len(arr), data)
        return max(jax.tree_util.tree_leaves(sizes))
    return len(data)


@partial(jax.jit, static_argnames=('padding',))
def random_crop(img, crop_from, padding):
    """Randomly crop an image.

    Args:
        img: Image to crop.
        crop_from: Coordinates to crop from.
        padding: Padding size.
    """
    padded_img = jnp.pad(img, ((padding, padding), (padding, padding), (0, 0)), mode='edge')
    return jax.lax.dynamic_slice(padded_img, crop_from, img.shape)


@partial(jax.jit, static_argnames=('padding',))
def batched_random_crop(imgs, crop_froms, padding):
    """Batched version of random_crop."""
    return jax.vmap(random_crop, (0, 0, None))(imgs, crop_froms, padding)


def _stack_obs_next_np_dict_fast(obs, next_obs, idxs, initial_state_idxs, k):
    """
    Faster stacking without moveaxis/reshape/concatenate:
      obs_out[name]  = concat along last channel of obs[t-k+1...t]
      next_out[name] = concat along last channel of obs[t-k+2...t] + next_obs[t]
    Assumes channel is last dim (.., C).
    """
    # (B, K) indices for obs: [t-k+1, ..., t]
    offsets = np.arange(k - 1, -1, -1, dtype=np.int32)[None, :]   # (1,K)
    obs_idx = idxs[:, None] - offsets                              # (B,K)
    obs_idx = np.maximum(obs_idx, initial_state_idxs[:, None])

    # obs part for next: [t-k+2, ..., t]
    obs_idx_shift = obs_idx[:, 1:]                                 # (B,K-1)

    obs_out = {}
    next_out = {}

    for name, a in obs.items():
        b = next_obs[name]

        # a: (N, ... , C)
        C = a.shape[-1]

        # ---------- obs stack ----------
        # output shape: (B, ... , C*K)
        out_shape = (idxs.shape[0],) + a.shape[1:-1] + (C * k,)
        out_obs = np.empty(out_shape, dtype=a.dtype)

        # fill channels: [frame0 | frame1 | ... | frameK-1]
        for j in range(k):
            x = a[obs_idx[:, j]]  # (B, ... , C)
            out_obs[..., j*C:(j+1)*C] = x

        obs_out[name] = out_obs

        # ---------- next_obs stack ----------
        out_next = np.empty(out_shape, dtype=a.dtype)

        # first K-1 come from obs (shifted)
        for j in range(k - 1):
            x = a[obs_idx_shift[:, j]]  # (B, ... , C)
            out_next[..., j*C:(j+1)*C] = x

        # last frame is next_obs[t]
        out_next[..., (k-1)*C:k*C] = b[idxs]  # (B, ... , C)

        next_out[name] = out_next

    return obs_out, next_out


def _get_stacked_force_np(
    state_arr: np.ndarray,
    initial_locs: np.ndarray,
    idxs,
    only_force_stack: int,
) -> np.ndarray | None:
    """
    Vectorized force/torque history:
      past frames: t-(K-1) ... t-1, clipped at episode start
    """
    K = only_force_stack
    if K is None or K <= 1:
        return None

    idxs = np.asarray(idxs, dtype=np.int32)
    scalar = (idxs.ndim == 0)
    if scalar:
        idxs = idxs[None]

    start_indices = initial_locs[np.searchsorted(initial_locs, idxs, side="right") - 1]

    # offsets = np.arange(K - 1, -1, -1, dtype=np.int32)[None, :]
    offsets = np.arange(K - 1, 0, -1, dtype=np.int32)[None, :]  
    past_idxs = idxs[:, None] - offsets                
    past_idxs = np.maximum(past_idxs, start_indices[:, None])

    past_state = state_arr[past_idxs]              

    ft = np.concatenate([past_state[..., 20:23], past_state[..., 29:32]], axis=-1)  
    out = ft.reshape(ft.shape[0], -1)                  
    return out[0] if scalar else out


class Dataset(FrozenDict):
    """Dataset class."""

    @classmethod
    def create(cls, freeze=False, **fields):
        """Create a dataset from the fields.

        Args:
            freeze: Whether to freeze the arrays.
            **fields: Keys and values of the dataset.
        """
        data = fields
        assert 'observations' in data
        if freeze:
            def _freeze(arr):
                if hasattr(arr, 'setflags'):
                    arr.setflags(write=False)
                return arr
            jax.tree_util.tree_map(_freeze, data)
            # jax.tree_util.tree_map(lambda arr: arr.setflags(write=False), data)
        return cls(data)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.size = get_size(self._dict)
        self.frame_stack = None  # Number of frames to stack; set outside the class.
        self.p_aug = None  # Image augmentation probability; set outside the class.
        self.return_next_actions = False  # Whether to additionally return next actions; set outside the class.
        self.only_force_stack = False  # Whether to only use frame stacking without other augmentations; set outside the class.
        self.ft_state_slices = ((20, 23), (29, 32))  # Default to the right arm FT channels.
        self.force_source = "state"  # "state", "ft_history", or "auto"; configured outside the class.
        # Compute terminal and initial locations.
        self.terminal_locs = np.nonzero(self['terminals'] > 0)[0]
        self.initial_locs = np.concatenate([[0], self.terminal_locs[:-1] + 1])

    def get_random_idxs(self, num_idxs):
        """Return `num_idxs` random indices."""
        return np.random.randint(self.size, size=num_idxs)

    def sample(self, batch_size: int, idxs=None):
        """Sample a batch of transitions."""
        if idxs is None:
            idxs = self.get_random_idxs(batch_size)
        batch = self.get_subset(idxs)
        if self.frame_stack:
            initial_state_idxs = self.initial_locs[np.searchsorted(self.initial_locs, idxs, side='right') - 1]

            obs_frames = []       # [ob[t-k+1], ..., ob[t]]
            next_obs_frames = []  # [ob[t-k+2], ..., ob[t], next_ob[t]]

            for i in reversed(range(self.frame_stack)):
                cur_idxs = np.maximum(idxs - i, initial_state_idxs)

                # ob[t-i]
                cur_obs_tree = jax.tree_util.tree_map(lambda arr: arr[cur_idxs], self['observations'])
                obs_frames.append(cur_obs_tree)

                # Shift the next-observation stack by one frame.
                if i != self.frame_stack - 1:
                    next_obs_frames.append(cur_obs_tree)

            # Append the environment next observation at t.
            next_obs_frames.append(
                jax.tree_util.tree_map(lambda arr: arr[idxs], self['next_observations'])
            )

            batch['observations']  = stack_tree_last_dim(obs_frames, axis=-1)
            batch['next_observations']  = stack_tree_last_dim(next_obs_frames, axis=-1)
        if self.only_force_stack and not self.frame_stack:
            state_arr = self._dict["observations"]["state"]
            force_hist = _get_stacked_force_np(state_arr, self.initial_locs, idxs, int(self.only_force_stack))
            if force_hist is not None:
                batch["observations"]["state"] = np.concatenate([batch["observations"]["state"], force_hist], axis=-1)

            next_idxs = np.minimum(idxs + 1, self.size - 1)
            next_force_hist = _get_stacked_force_np(state_arr, self.initial_locs, next_idxs, int(self.only_force_stack))
            if next_force_hist is not None:
                batch["next_observations"]["state"] = np.concatenate(
                    [batch["next_observations"]["state"], next_force_hist],
                    axis=-1,
                )
        return batch

    # @jax.jit
    # def sample_sequence(self, batch_size, sequence_length, discount):
    #     """
    #     This function handles nested dictionaries for
    #     observations using tree_map.
    #     """
    #     idxs = np.random.randint(self.size - sequence_length + 1, size=batch_size)

    #     # Helper function to index arrays or map indexing over dictionaries
    #     def get_batch(data, indices):
    #         return jax.tree_util.tree_map(lambda arr: arr[indices], data)

    #     if self.frame_stack:
    #         initial_state_idxs = self.initial_locs[np.searchsorted(self.initial_locs, idxs, side='right') - 1]

    #         obs_frames = []       # [ob[t-k+1], ..., ob[t]]
    #         next_obs_frames = []  # [ob[t-k+2], ..., ob[t], next_ob[t]]

    #         for i in reversed(range(self.frame_stack)):
    #             cur_idxs = np.maximum(idxs - i, initial_state_idxs)

    #             # ob[t-i]
    #             cur_obs_tree = jax.tree_util.tree_map(lambda arr: arr[cur_idxs], self['observations'])
    #             obs_frames.append(cur_obs_tree)

    #             # Shift the next-observation stack by one frame.
    #             if i != self.frame_stack - 1:
    #                 next_obs_frames.append(cur_obs_tree)

    #         # Append the environment next observation at t.
    #         next_obs_frames.append(
    #             jax.tree_util.tree_map(lambda arr: arr[idxs], self['next_observations'])
    #         )

    #         batch_observations = stack_tree_last_dim(obs_frames, axis=-1)
    #         batch_next_observations = stack_tree_last_dim(next_obs_frames, axis=-1)

    #     else:
    #         batch_observations = get_batch(self._dict['observations'], idxs)
    #         batch_next_observations = get_batch(self._dict['next_observations'], idxs + sequence_length - 1)

            
    #     # Pre-compute all required indices
    #     all_idxs = idxs[:, None] + np.arange(sequence_length)[None, :]
    #     all_idxs = all_idxs.flatten()
        
    #     no_obs_dict = {k: v for k, v in self._dict.items() if k != 'observations' and k != 'next_observations'}
    #     full_sequence_batch = get_batch(no_obs_dict, all_idxs)
    #     # Reshape each leaf in the observations pytree
    #     # batch_observations = jax.tree_util.tree_map(
    #     #     lambda arr: arr.reshape(batch_size, sequence_length, *arr.shape[1:]),
    #     #     full_sequence_batch['observations']
    #     # )
    #     # batch_next_observations = jax.tree_util.tree_map(
    #     #     lambda arr: arr.reshape(batch_size, sequence_length, *arr.shape[1:]),
    #     #     full_sequence_batch['next_observations']
    #     # )
        
    #     # Actions and other arrays are not nested
    #     batch_actions = full_sequence_batch['actions'].reshape(batch_size, sequence_length, *self['actions'].shape[1:])
    #     batch_rewards = full_sequence_batch['rewards'].reshape(batch_size, sequence_length, *self['rewards'].shape[1:])
    #     batch_masks = full_sequence_batch['masks'].reshape(batch_size, sequence_length, *self['masks'].shape[1:])
    #     batch_terminals = full_sequence_batch['terminals'].reshape(batch_size, sequence_length, *self['terminals'].shape[1:])
    #     # Calculate next_actions
    #     next_action_idxs = np.minimum(all_idxs + 1, self.size - 1)
    #     batch_next_actions = self['actions'][next_action_idxs].reshape(batch_size, sequence_length, *self['actions'].shape[1:])

    #     # (Reward/mask calculation logic remains the same)
    #     rewards = np.zeros((batch_size, sequence_length), dtype=float)
    #     masks = np.ones((batch_size, sequence_length), dtype=float)
    #     terminals = np.zeros((batch_size, sequence_length), dtype=float)
    #     valid = np.ones((batch_size, sequence_length), dtype=float)
        
    #     rewards[:, 0] = batch_rewards[:, 0].squeeze()
    #     masks[:, 0] = batch_masks[:, 0].squeeze()
    #     terminals[:, 0] = batch_terminals[:, 0].squeeze()
        
    #     discount_powers = discount ** np.arange(sequence_length)
    #     for i in range(1, sequence_length):
    #         rewards[:, i] = rewards[:, i-1] + batch_rewards[:, i].squeeze() * discount_powers[i]
    #         masks[:, i] = np.minimum(masks[:, i-1], batch_masks[:, i].squeeze())
    #         terminals[:, i] = np.maximum(terminals[:, i-1], batch_terminals[:, i].squeeze())
    #         valid[:, i] = 1.0 - terminals[:, i-1]
        
    #     batch = dict(
    #         observations=batch_observations,
    #         # full_observations=batch_observations,
    #         actions=batch_actions,
    #         masks=masks,
    #         rewards=rewards,
    #         terminals=terminals,
    #         valid=valid,
    #         next_observations=batch_next_observations,
    #         # next_observations=batch['next_observations'],
    #         next_actions=batch_next_actions,
    #     )

    #     return batch
    def _get_stacked_force(self, idxs):
        K = self.only_force_stack
        if K is None or K <= 1:
            return None

        state_arr = self._dict['observations']['state']  # (N, state_dim)
        idxs = np.asarray(idxs, dtype=np.int32)

        # Promote scalar indices to a batch, then squeeze at return.
        scalar = (idxs.ndim == 0)
        if scalar:
            idxs = idxs[None]

        # Episode start index for each sampled transition.
        start_indices = self.initial_locs[np.searchsorted(self.initial_locs, idxs, side='right') - 1]  # (B,)

        # Past-index matrix with shape (B, K-1).
        offsets = np.arange(1, K, dtype=np.int32)[None, :]            # (1, K-1)
        past_idxs = idxs[:, None] - offsets                           # (B, K-1)
        past_idxs = np.maximum(past_idxs, start_indices[:, None])

        past_state = state_arr[past_idxs]                             # (B, K-1, state_dim)

        # Right Force 20:23, Right Torque 29:32
        ft = np.concatenate([past_state[..., 20:23], past_state[..., 29:32]], axis=-1)  # (B, K-1, 6)
        out = ft.reshape(ft.shape[0], -1)                             # (B, (K-1)*6)

        return out[0] if scalar else out

    def _get_ft_state_slices(self):
        return getattr(self, "ft_state_slices", ((20, 23), (29, 32)))

    def _get_force_source(self):
        return getattr(self, "force_source", "state")

    def _extract_ft_from_state(self, state_arr):
        ft_chunks = []
        for start, end in self._get_ft_state_slices():
            if state_arr.shape[-1] >= end:
                ft_chunks.append(state_arr[..., start:end])

        if not ft_chunks:
            raise ValueError(
                f"Could not extract FT channels from state with shape {state_arr.shape} "
                f"using slices {self._get_ft_state_slices()}."
            )

        return np.concatenate(ft_chunks, axis=-1)

    def get_sequence_start_idxs(self, sequence_length):
        num_sequences = max(self.size - sequence_length + 1, 0)
        return np.arange(num_sequences, dtype=np.int32)

    def get_sequence_batch(self, idxs, sequence_length, discount):
        idxs = np.asarray(idxs, dtype=np.int32)
        if idxs.ndim == 0:
            idxs = idxs[None]
        batch_size = idxs.shape[0]
        seq = np.arange(sequence_length, dtype=np.int32)[None, :]
        seq_idxs = idxs[:, None] + seq

        actions = self["actions"][seq_idxs]
        rewards_seq = self["rewards"][seq_idxs]
        masks_seq = self["masks"][seq_idxs]
        terminals_seq = self["terminals"][seq_idxs]

        next_actions = self["actions"][np.minimum(seq_idxs + 1, self.size - 1)]
        if self.frame_stack:
            k = int(self.frame_stack)
            initial_state_idxs = self.initial_locs[np.searchsorted(self.initial_locs, idxs, side="right") - 1]

            observations, next_observations = _stack_obs_next_np_dict_fast(
                obs=self["observations"],
                next_obs=self["next_observations"],
                idxs=idxs,
                initial_state_idxs=initial_state_idxs,
                k=k,
            )
        else:
            observations = {k: v[idxs] for k, v in self["observations"].items()}
            next_idxs = np.minimum(idxs + sequence_length - 1, self.size - 1)
            next_observations = {k: v[next_idxs] for k, v in self["next_observations"].items()}

        disc = (discount ** np.arange(sequence_length, dtype=np.float32))[None, :]
        r = rewards_seq.squeeze(-1) if (rewards_seq.ndim == 3 and rewards_seq.shape[-1] == 1) else rewards_seq
        rewards = np.cumsum(r * disc, axis=1).astype(np.float32)

        m = masks_seq.squeeze(-1) if (masks_seq.ndim == 3 and masks_seq.shape[-1] == 1) else masks_seq
        t = terminals_seq.squeeze(-1) if (terminals_seq.ndim == 3 and terminals_seq.shape[-1] == 1) else terminals_seq

        masks = np.minimum.accumulate(m, axis=1).astype(np.float32)
        terminals = np.maximum.accumulate(t, axis=1).astype(np.float32)

        valid = 1.0 - np.concatenate(
            [np.zeros((batch_size, 1), dtype=np.float32), terminals[:, :-1].astype(np.float32)],
            axis=1,
        )

        batch = dict(
            observations=observations,
            actions=actions,
            next_actions=next_actions,
            next_observations=next_observations,
            rewards=rewards,
            masks=masks,
            terminals=terminals,
            valid=valid,
        )

        if self.only_force_stack and not self.frame_stack:
            state_arr = self._dict["observations"]["state"]
            force_hist = _get_stacked_force_np(state_arr, self.initial_locs, idxs, int(self.only_force_stack))
            if force_hist is not None:
                batch["observations"]["state"] = np.concatenate([batch["observations"]["state"], force_hist], axis=-1)

            next_idxs = np.minimum(idxs + sequence_length - 1, self.size - 1)
            next_force_hist = _get_stacked_force_np(state_arr, self.initial_locs, next_idxs, int(self.only_force_stack))
            if next_force_hist is not None:
                batch["next_observations"]["state"] = np.concatenate(
                    [batch["next_observations"]["state"], next_force_hist],
                    axis=-1,
                )
        return batch

    def get_sequence_batch_with_ft_history(
        self,
        idxs,
        sequence_length,
        discount,
        ft_history_length=None,
        motion_history_length=None,
    ):
        idxs = np.asarray(idxs, dtype=np.int32)
        if idxs.ndim == 0:
            idxs = idxs[None]
        batch_size = idxs.shape[0]
        seq = np.arange(sequence_length, dtype=np.int32)[None, :]
        if self.terminal_locs.size:
            terminal_pos = np.searchsorted(self.terminal_locs, idxs, side="left")
            terminal_pos = np.minimum(terminal_pos, self.terminal_locs.size - 1)
            episode_end_idxs = self.terminal_locs[terminal_pos].astype(np.int32)
        else:
            episode_end_idxs = np.full_like(idxs, self.size - 1, dtype=np.int32)
        seq_idxs = np.minimum(idxs[:, None] + seq, episode_end_idxs[:, None])
        future_seq_idxs = np.minimum(seq_idxs + 1, episode_end_idxs[:, None])

        actions = self["actions"][seq_idxs]
        rewards_seq = self["rewards"][seq_idxs]
        masks_seq = self["masks"][seq_idxs]
        terminals_seq = self["terminals"][seq_idxs]
        next_actions = self["actions"][future_seq_idxs]

        initial_state_idxs = self.initial_locs[np.searchsorted(self.initial_locs, idxs, side="right") - 1]
        next_idxs = np.minimum(idxs + sequence_length - 1, episode_end_idxs)
        next_initial_state_idxs = self.initial_locs[np.searchsorted(self.initial_locs, next_idxs, side="right") - 1]

        if self.frame_stack:
            k = int(self.frame_stack)
            observations, next_observations = _stack_obs_next_np_dict_fast(
                obs=self["observations"],
                next_obs=self["next_observations"],
                idxs=idxs,
                initial_state_idxs=initial_state_idxs,
                k=k,
            )
        else:
            observations = {k: v[idxs] for k, v in self["observations"].items()}
            next_observations = {k: v[next_idxs] for k, v in self["next_observations"].items()}

        source = self._get_force_source()
        use_native_ft_history = (
            source in ("auto", "ft_history")
            and "ft_history" in self._dict["observations"]
        )

        if use_native_ft_history:
            ft_arr = self._dict["observations"]["ft_history"]
        elif source in ("auto", "state"):
            state_arr = self._dict["observations"]["state"]
            ft_arr = self._extract_ft_from_state(state_arr)
        else:
            raise ValueError(
                f"Unknown force source '{source}'. Expected one of "
                f"('state', 'ft_history', 'auto')."
            )

        if source == "ft_history" and not use_native_ft_history:
            raise ValueError(
                "force_source='ft_history' was requested, but the dataset does not contain "
                "'observations/ft_history'."
            )

        history_len = int(ft_history_length or sequence_length)
        motion_len = int(motion_history_length or history_len)

        history_offsets = np.arange(history_len - 1, -1, -1, dtype=np.int32)[None, :]
        history_idxs = idxs[:, None] - history_offsets
        history_idxs = np.maximum(history_idxs, initial_state_idxs[:, None])

        next_history_idxs = next_idxs[:, None] - history_offsets
        next_history_idxs = np.maximum(next_history_idxs, next_initial_state_idxs[:, None])

        observations["force_history"] = ft_arr[history_idxs]
        next_observations["force_history"] = ft_arr[next_history_idxs]
        future_force_chunk = ft_arr[future_seq_idxs]

        state_arr = self._dict["observations"]["state"]
        action_arr = self["actions"]
        motion_offsets = np.arange(motion_len, -1, -1, dtype=np.int32)[None, :]
        motion_action_offsets = np.arange(motion_len, 0, -1, dtype=np.int32)[None, :]

        motion_state_idxs = idxs[:, None] - motion_offsets
        motion_state_idxs = np.maximum(motion_state_idxs, initial_state_idxs[:, None])
        motion_states = state_arr[motion_state_idxs]
        observations["delta_state_history"] = motion_states[:, 1:, :] - motion_states[:, :-1, :]
        motion_action_idxs = idxs[:, None] - motion_action_offsets
        motion_action_idxs = np.maximum(motion_action_idxs, initial_state_idxs[:, None])
        observations["motion_action_history"] = action_arr[motion_action_idxs]

        next_motion_state_idxs = next_idxs[:, None] - motion_offsets
        next_motion_state_idxs = np.maximum(next_motion_state_idxs, next_initial_state_idxs[:, None])
        next_motion_states = state_arr[next_motion_state_idxs]
        next_observations["delta_state_history"] = (
            next_motion_states[:, 1:, :] - next_motion_states[:, :-1, :]
        )
        next_motion_action_idxs = next_idxs[:, None] - motion_action_offsets
        next_motion_action_idxs = np.maximum(next_motion_action_idxs, next_initial_state_idxs[:, None])
        next_observations["motion_action_history"] = action_arr[next_motion_action_idxs]

        disc = (discount ** np.arange(sequence_length, dtype=np.float32))[None, :]
        r = rewards_seq.squeeze(-1) if (rewards_seq.ndim == 3 and rewards_seq.shape[-1] == 1) else rewards_seq
        rewards = np.cumsum(r * disc, axis=1).astype(np.float32)

        m = masks_seq.squeeze(-1) if (masks_seq.ndim == 3 and masks_seq.shape[-1] == 1) else masks_seq
        t = terminals_seq.squeeze(-1) if (terminals_seq.ndim == 3 and terminals_seq.shape[-1] == 1) else terminals_seq

        masks = np.minimum.accumulate(m, axis=1).astype(np.float32)
        terminals = np.maximum.accumulate(t, axis=1).astype(np.float32)

        valid = 1.0 - np.concatenate(
            [np.zeros((batch_size, 1), dtype=np.float32), terminals[:, :-1].astype(np.float32)],
            axis=1,
        )

        batch = dict(
            observations=observations,
            actions=actions,
            next_actions=next_actions,
            next_observations=next_observations,
            rewards=rewards,
            masks=masks,
            terminals=terminals,
            valid=valid,
            future_force_chunk=future_force_chunk,
        )

        return batch

    def sample_sequence(self, batch_size, sequence_length, discount):
        idxs = np.random.randint(self.size - sequence_length + 1, size=batch_size).astype(np.int32)
        return self.get_sequence_batch(idxs, sequence_length, discount)

    def sample_sequence_with_ft_history(
        self,
        batch_size,
        sequence_length,
        discount,
        ft_history_length=None,
        motion_history_length=None,
    ):
        idxs = np.random.randint(self.size - sequence_length + 1, size=batch_size).astype(np.int32)
        return self.get_sequence_batch_with_ft_history(
            idxs,
            sequence_length,
            discount,
            ft_history_length=ft_history_length,
            motion_history_length=motion_history_length,
        )

    def sample_sequence_with_force(self, batch_size, sequence_length, discount):
        idxs = np.random.randint(self.size - sequence_length + 1, size=batch_size).astype(np.int32)
        seq = np.arange(sequence_length, dtype=np.int32)[None, :]
        seq_idxs = idxs[:, None] + seq  # (B, L)
        import time
        # start = time.time()
        actions = self["actions"][seq_idxs]
        rewards_seq = self["rewards"][seq_idxs]
        masks_seq = self["masks"][seq_idxs]
        terminals_seq = self["terminals"][seq_idxs]

        next_actions = self["actions"][np.minimum(seq_idxs + 1, self.size - 1)]

        future_seq_idxs = np.minimum(seq_idxs + 1, self.size - 1)
        
        # future_force_chunk shape: (batch, sequence_length, 10, force_dim).
        future_force_chunk = self._dict["observations"]["ft_history"][future_seq_idxs]

        # end = time.time()
        # print(f"Indexing time: {end - start:.4f} seconds")
        # start = time.time()
        if self.frame_stack:
            k = int(self.frame_stack)
            initial_state_idxs = self.initial_locs[np.searchsorted(self.initial_locs, idxs, side="right") - 1]

            observations, next_observations = _stack_obs_next_np_dict_fast(
                obs=self["observations"],
                next_obs=self["next_observations"],
                idxs=idxs,
                initial_state_idxs=initial_state_idxs,
                k=k,
            )
        else:
            observations = {k: v[idxs] for k, v in self["observations"].items()}
            next_idxs = np.minimum(idxs + sequence_length - 1, self.size - 1)
            next_observations = {k: v[next_idxs] for k, v in self["next_observations"].items()}
        # end = time.time()
        # print(f"Observation stacking time: {end - start:.4f} seconds")
        # ---- discounted cumsum rewards (vectorized) ----
        disc = (discount ** np.arange(sequence_length, dtype=np.float32))[None, :]
        r = rewards_seq.squeeze(-1) if (rewards_seq.ndim == 3 and rewards_seq.shape[-1] == 1) else rewards_seq
        rewards = np.cumsum(r * disc, axis=1).astype(np.float32)

        m = masks_seq.squeeze(-1) if (masks_seq.ndim == 3 and masks_seq.shape[-1] == 1) else masks_seq
        t = terminals_seq.squeeze(-1) if (terminals_seq.ndim == 3 and terminals_seq.shape[-1] == 1) else terminals_seq

        masks = np.minimum.accumulate(m, axis=1).astype(np.float32)
        terminals = np.maximum.accumulate(t, axis=1).astype(np.float32)

        valid = 1.0 - np.concatenate(
            [np.zeros((batch_size, 1), dtype=np.float32), terminals[:, :-1].astype(np.float32)],
            axis=1,
        )

        batch = dict(
            observations=observations,
            actions=actions,
            next_actions=next_actions,
            next_observations=next_observations,
            rewards=rewards,
            masks=masks,
            terminals=terminals,
            valid=valid,
            future_force_chunk=future_force_chunk
        )

        # ---- force history (only when not frame_stack) ----
        if self.only_force_stack and not self.frame_stack:
            # start = time.time()

            state_arr = self._dict["observations"]["state"]
            force_hist = _get_stacked_force_np(state_arr, self.initial_locs, idxs, int(self.only_force_stack))
            if force_hist is not None:
                batch["observations"]["state"] = np.concatenate([batch["observations"]["state"], force_hist], axis=-1)

            next_idxs = np.minimum(idxs + sequence_length - 1, self.size - 1)
            next_force_hist = _get_stacked_force_np(state_arr, self.initial_locs, next_idxs, int(self.only_force_stack))
            if next_force_hist is not None:
                batch["next_observations"]["state"] = np.concatenate(
                    [batch["next_observations"]["state"], next_force_hist],
                    axis=-1,
                )
            # end = time.time()
            # print(f"Force stacking time: {end - start:.4f} seconds")
        return batch
        
    def get_subset(self, idxs):
        """Return a subset of the dataset given the indices."""
        result = jax.tree_util.tree_map(lambda arr: arr[idxs], self._dict)
        if self.return_next_actions:
            # WARNING: This is incorrect at the end of the trajectory. Use with caution.
            result['next_actions'] = self._dict['actions'][np.minimum(idxs + 1, self.size - 1)]
        return result

    def augment(self, batch, keys):
        """Apply image augmentation to the given keys."""
        padding = 3
        batch_size = len(batch['actions'])
        crop_froms = np.random.randint(0, 2 * padding + 1, (batch_size, 2))
        crop_froms = np.concatenate([crop_froms, np.zeros((batch_size, 1), dtype=np.int64)], axis=1)
        for key in keys:
            batch[key] = jax.tree_util.tree_map(
                lambda arr: np.array(batched_random_crop(arr, crop_froms, padding)) if len(arr.shape) == 4 else arr,
                batch[key],
            )


class ReplayBuffer(Dataset):
    """Replay buffer class.

    This class extends Dataset to support adding transitions.
    """

    @classmethod
    def create(cls, transition, size):
        """Create a replay buffer from the example transition.

        Args:
            transition: Example transition (dict).
            size: Size of the replay buffer.
        """

        def create_buffer(example):
            example = np.array(example)
            return np.zeros((size, *example.shape), dtype=example.dtype)

        buffer_dict = jax.tree_util.tree_map(create_buffer, transition)
        return cls(buffer_dict)

    @classmethod
    def create_from_initial_dataset(cls, init_dataset, size):
        """Create a replay buffer from the initial dataset.

        Args:
            init_dataset: Initial dataset.
            size: Size of the replay buffer.
        """

        def create_buffer(init_buffer):
            buffer = np.zeros((size, *init_buffer.shape[1:]), dtype=init_buffer.dtype)
            buffer[: len(init_buffer)] = init_buffer
            return buffer

        buffer_dict = jax.tree_util.tree_map(create_buffer, init_dataset)
        dataset = cls(buffer_dict)
        dataset.size = dataset.pointer = get_size(init_dataset)
        return dataset

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_size = get_size(self._dict)
        self.size = 0
        self.pointer = 0

    def add_transition(self, transition):
        """Add a transition to the replay buffer."""

        def set_idx(buffer, new_element):
            buffer[self.pointer] = new_element

        jax.tree_util.tree_map(set_idx, self._dict, transition)
        self.pointer = (self.pointer + 1) % self.max_size
        self.size = max(self.pointer, self.size)

    def clear(self):
        """Clear the replay buffer."""
        self.size = self.pointer = 0

def add_history(dataset, history_length):

    size = dataset.size
    (terminal_locs,) = np.nonzero(dataset['terminals'] > 0)
    initial_locs = np.concatenate([[0], terminal_locs[:-1] + 1])
    assert terminal_locs[-1] == size - 1

    idxs = np.arange(size)
    initial_state_idxs = initial_locs[np.searchsorted(initial_locs, idxs, side='right') - 1]
    obs_rets = []
    acts_rets = []
    for i in reversed(range(1, history_length)):
        cur_idxs = np.maximum(idxs - i, initial_state_idxs)
        outside = (idxs - i < initial_state_idxs)[..., None]
        obs_rets.append(jax.tree_util.tree_map(lambda arr: arr[cur_idxs] * (~outside) + np.zeros_like(arr[cur_idxs]) * outside, 
            dataset['observations']))
        acts_rets.append(jax.tree_util.tree_map(lambda arr: arr[cur_idxs] * (~outside) + np.zeros_like(arr[cur_idxs]) * outside, 
            dataset['actions']))
    observation_history, action_history = jax.tree_util.tree_map(lambda *args: np.stack(args, axis=-2), *obs_rets),\
        jax.tree_util.tree_map(lambda *args: np.stack(args, axis=-2), *acts_rets)

    dataset = Dataset(dataset.copy(dict(
        observation_history=observation_history,
        action_history=action_history)))
    
    return dataset
