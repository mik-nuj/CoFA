#!/usr/bin/env python3
"""Convert raw demonstration pickle files into HDF5 files used by CoFA.

The converter expects each pickle file to contain a list of transition
records with image observations, proprioceptive state, right-arm F/T history,
actions, rewards, terminals, and success metadata.
"""

from __future__ import annotations

import argparse
import glob
import pickle
import traceback
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
from tqdm import tqdm


STATE_NAME_TO_IDX = {
    "left/gripper_pose": [0],
    "left/tcp_force": list(range(1, 4)),
    "left/tcp_pose": list(range(4, 10)),
    "left/tcp_torque": list(range(10, 13)),
    "left/tcp_vel": list(range(13, 19)),
    "right/gripper_pose": [19],
    "right/tcp_force": list(range(20, 23)),
    "right/tcp_pose": list(range(23, 29)),
    "right/tcp_torque": list(range(29, 32)),
    "right/tcp_vel": list(range(32, 38)),
}


def parse_index_spec(spec: str | None) -> list[int] | None:
    if not spec:
        return None
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = map(int, part.split("-", 1))
            out.extend(range(min(start, end), max(start, end) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def parse_state_name_spec(spec: str | None) -> list[int] | None:
    if not spec:
        return None
    out: list[int] = []
    for name in spec.split(","):
        name = name.strip()
        if not name:
            continue
        if name not in STATE_NAME_TO_IDX:
            raise ValueError(f"Unknown state name: {name}")
        out.extend(STATE_NAME_TO_IDX[name])
    return sorted(set(out))


def resize_image(image: np.ndarray, size: tuple[int, int], enabled: bool) -> np.ndarray:
    if not enabled:
        return image
    pil_image = Image.fromarray(np.uint8(image))
    return np.asarray(pil_image.resize(size, Image.BICUBIC), dtype=np.uint8)


def arr1d(value) -> np.ndarray:
    return np.asarray(value, dtype=np.float32).reshape(-1)


def zero_indices(vec: np.ndarray, indices: list[int] | None) -> np.ndarray:
    out = np.asarray(vec, dtype=np.float32).reshape(-1).copy()
    if indices:
        valid = [idx for idx in indices if 0 <= idx < out.size]
        out[valid] = 0.0
    return out


def split_episodes(transitions: list[dict]) -> list[list[dict]]:
    episodes: list[list[dict]] = []
    current: list[dict] = []
    for transition in transitions:
        current.append(transition)
        if transition.get("infos", {}).get("succeed", False):
            episodes.append(current)
            current = []
    if current:
        episodes.append(current)
    return episodes


def trim_static_padding(episode: list[dict], tail_padding: int) -> list[dict]:
    start = 0
    while start < len(episode) and np.all(np.asarray(episode[start]["actions"]) == 0):
        start += 1
    if start == len(episode):
        return []

    end = len(episode) - 1
    while end >= 0 and np.all(np.asarray(episode[end]["actions"]) == 0):
        end -= 1
    return episode[start : min(len(episode), end + 1 + int(tail_padding))]


def convert_episode(
    episode: list[dict],
    *,
    resize: bool,
    image_size: tuple[int, int],
    state_zero_indices: list[int] | None,
) -> dict[str, np.ndarray] | None:
    if not episode:
        return None

    obs_front, obs_wrist, obs_state, obs_ft = [], [], [], []
    next_front, next_wrist, next_state, next_ft = [], [], [], []
    actions, rewards, terminals = [], [], []

    for step in episode:
        obs = step["observations"]
        next_obs = step["next_observations"]

        obs_front.append(resize_image(np.squeeze(obs["front_cam"], axis=0), image_size, resize))
        obs_wrist.append(resize_image(np.squeeze(obs["right_wrist_cam"], axis=0), image_size, resize))
        obs_state.append(zero_indices(arr1d(obs["state"]), state_zero_indices))
        obs_ft.append(np.squeeze(obs["right_force_history"], axis=0).astype(np.float32))

        next_front.append(resize_image(np.squeeze(next_obs["front_cam"], axis=0), image_size, resize))
        next_wrist.append(resize_image(np.squeeze(next_obs["right_wrist_cam"], axis=0), image_size, resize))
        next_state.append(zero_indices(arr1d(next_obs["state"]), state_zero_indices))
        next_ft.append(np.squeeze(next_obs["right_force_history"], axis=0).astype(np.float32))

        actions.append(arr1d(step["actions"]))
        rewards.append(-1.0 if step["rewards"] == 0 else 0.0)
        terminals.append(bool(step["dones"]))

    if terminals:
        terminals[-1] = True
        rewards[-1] = 0.0

    return {
        "observations/image_front": np.asarray(obs_front, dtype=np.uint8),
        "observations/image_wrist_right": np.asarray(obs_wrist, dtype=np.uint8),
        "observations/state": np.asarray(obs_state, dtype=np.float32),
        "observations/ft_history": np.asarray(obs_ft, dtype=np.float32),
        "actions": np.asarray(actions, dtype=np.float32),
        "rewards": np.asarray(rewards, dtype=np.float32).reshape(-1, 1),
        "next_observations/image_front": np.asarray(next_front, dtype=np.uint8),
        "next_observations/image_wrist_right": np.asarray(next_wrist, dtype=np.uint8),
        "next_observations/state": np.asarray(next_state, dtype=np.float32),
        "next_observations/ft_history": np.asarray(next_ft, dtype=np.float32),
        "terminals": np.asarray(terminals, dtype=np.bool_).reshape(-1, 1),
    }


def convert_file(
    input_path: Path,
    output_dir: Path,
    *,
    resize: bool,
    image_size: tuple[int, int],
    state_zero_indices: list[int] | None,
    tail_padding: int,
) -> str:
    try:
        with input_path.open("rb") as f:
            transitions = pickle.load(f)

        processed = []
        for episode in split_episodes(transitions):
            converted = convert_episode(
                trim_static_padding(episode, tail_padding),
                resize=resize,
                image_size=image_size,
                state_zero_indices=state_zero_indices,
            )
            if converted is not None:
                processed.append(converted)
        if not processed:
            return f"skipped empty episode: {input_path.name}"

        output = {}
        for key in processed[0]:
            output[key] = np.concatenate([episode[key] for episode in processed], axis=0)

        with h5py.File(output_dir / f"{input_path.stem}.h5", "w") as f:
            for key, value in output.items():
                f.create_dataset(key, data=value, compression="gzip")
        return f"converted: {input_path.name}"
    except Exception:
        return f"failed: {input_path}\n{traceback.format_exc()}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, help="Directory containing raw pickle files.")
    parser.add_argument("--output-dir", required=True, help="Directory where converted HDF5 files are written.")
    parser.add_argument("--resize", action="store_true", help="Resize images before saving.")
    parser.add_argument("--image-size", type=int, nargs=2, default=(128, 128), metavar=("H", "W"))
    parser.add_argument("--tail-padding", type=int, default=5, help="Number of trailing zero-action steps to keep.")
    parser.add_argument("--limit-files", type=int, default=0, help="Optional conversion limit for debugging.")
    parser.add_argument("--state-zero-idx", default=None, help="Comma/range state indices to set to zero, e.g. '0,5-9'.")
    parser.add_argument("--state-zero-name", default=None, help="Named state groups to set to zero.")
    args = parser.parse_args()

    input_dir = Path(args.input_dir).expanduser()
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    state_zero_indices = sorted(
        set((parse_index_spec(args.state_zero_idx) or []) + (parse_state_name_spec(args.state_zero_name) or []))
    )
    if not state_zero_indices:
        state_zero_indices = None

    paths = sorted(Path(p) for p in glob.glob(str(input_dir / "**" / "*.pkl"), recursive=True))
    if args.limit_files > 0:
        paths = paths[: args.limit_files]

    for path in tqdm(paths, desc="converting"):
        print(
            convert_file(
                path,
                output_dir,
                resize=args.resize,
                image_size=tuple(args.image_size),
                state_zero_indices=state_zero_indices,
                tail_padding=args.tail_padding,
            )
        )


if __name__ == "__main__":
    main()
