import glob, tqdm, os
import numpy as np
import json
import h5py

def symlog(v, temperature=1.0):
    log_value = np.log(1.0+np.abs(v)*temperature) / np.log(1.0+temperature)
    return np.sign(v) * log_value

def invsymlog(v, temperature=1.0):
    exp_value = (np.exp(np.log(1.0+temperature) * np.abs(v)) - 1.0) / temperature
    return np.sign(v) * exp_value

# Worker-process initializer.
def init_worker(data_dict, keys_list):
    """
    Called once when each worker process starts to attach shared arrays.
    """
    global final_data_global, all_dataset_keys_global
    final_data_global = data_dict
    all_dataset_keys_global = keys_list

# Worker function for parallel HDF5 loading.
def load_chunk(task):
    """
    Read one HDF5 file and write it into the shared arrays.
    """
    path, start_idx, size = task
    end_idx = start_idx + size
    try:
        with h5py.File(path, 'r') as f:
            for key in all_dataset_keys_global:
                final_data_global[key][start_idx:end_idx] = f[key][()]
        return size
    except Exception as e:
        print(f"\n[warning] Failed to process file '{path}': {e}")
        return 0

# ======================================================
# Load state_norm.json, or compute and save it if missing.
# ======================================================
def load_state_norm(dataset_dir):
    state_norm_path = os.path.join(dataset_dir, "state_norm.json")

    # 1) Load JSON when available.
    if os.path.exists(state_norm_path):
        with open(state_norm_path, "r") as f:
            state_norm = json.load(f)

        # Convert list values to NumPy arrays when possible.
        try:
            state_norm = np.array(state_norm)
        except Exception:
            pass

        # print(f"[load_state_norm_json] Loaded state_norm from {load_path}")
        return state_norm

    # 2) Compute from all HDF5 files when no cached stats exist.
    print(f"[state_norm] No state_norm.json found. Computing from h5 files in {dataset_dir}")

    state_list = []

    h5_files = [
        os.path.join(dataset_dir, f)
        for f in os.listdir(dataset_dir)
        if f.endswith(".h5") or f.endswith(".hdf5")
    ]

    if len(h5_files) == 0:
        raise FileNotFoundError(f"No h5 files found in {dataset_dir}")

    for h5_path in h5_files:
        try:
            with h5py.File(h5_path, "r") as f:
                if "observations" in f and "state" in f["observations"]:
                    states = f["observations"]["state"][:]
                    state_list.append(states)
                    print(f"[state_norm] Loaded state from {h5_path}")
        except Exception as e:
            print(f"[state_norm] Failed to read {h5_path}: {e}")

    if len(state_list) == 0:
        raise ValueError("No state data found in any h5 file.")

    all_states = np.concatenate(state_list, axis=0)

    # Compute mean/std.
    state_mean = np.mean(all_states, axis=0)
    state_std = np.std(all_states, axis=0) + 1e-8

    state_norm = {
        "mean": state_mean.tolist(),
        "std": state_std.tolist(),
    }

    save_path = os.path.join(dataset_dir, "state_norm.json")
    with open(save_path, "w") as f:
        json.dump(state_norm, f, indent=4)

    print(f"[state_norm] Computed and saved to {state_norm_path}")

    return state_norm


def _normalize_norm_stats(norm_stats):
    if norm_stats is None:
        return None

    normalized = dict(norm_stats)
    for key in ("state_mean", "state_std", "ft_mean", "ft_std"):
        if key in normalized and normalized[key] is not None:
            normalized[key] = np.asarray(normalized[key], dtype=np.float32)
    return normalized


def save_norm_stats(path, norm_stats):
    """Save normalization statistics used to preprocess a training dataset."""
    norm_stats = _normalize_norm_stats(norm_stats)
    if norm_stats is None:
        raise ValueError("norm_stats must not be None.")

    arrays = {}
    metadata = {}
    for key, value in norm_stats.items():
        if isinstance(value, np.ndarray):
            arrays[key] = value.astype(np.float32)
        else:
            metadata[key] = value
    arrays["metadata_json"] = np.asarray(json.dumps(metadata, sort_keys=True))
    np.savez_compressed(path, **arrays)


def load_norm_stats(path):
    """Load training-set normalization statistics from an NPZ file."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Normalization statistics not found: {path}. "
            "Run training first so normalization.npz is saved with the checkpoint, "
            "or pass --normalization-stats explicitly."
        )

    stats = {}
    with np.load(path, allow_pickle=False) as data:
        metadata = {}
        if "metadata_json" in data:
            metadata = json.loads(str(data["metadata_json"].item()))
        stats.update(metadata)
        for key in ("state_mean", "state_std", "ft_mean", "ft_std"):
            if key in data:
                stats[key] = data[key].astype(np.float32)
    return _normalize_norm_stats(stats)


def _resolve_norm_pair(norm_stats, mean_key, std_key, fallback_mean, fallback_std):
    if norm_stats is None:
        return fallback_mean, fallback_std

    mean = np.asarray(norm_stats.get(mean_key, fallback_mean), dtype=np.float32)
    std = np.asarray(norm_stats.get(std_key, fallback_std), dtype=np.float32)
    return mean, std


def _build_norm_stats(
    state_mean,
    state_std,
    *,
    ft_mean=None,
    ft_std=None,
    symlog_temp=10.0,
    arm_type="right",
    gripper_action_relabel=True,
    state_normalization=True,
    action_normalization=True,
):
    return {
        "state_mean": np.asarray(state_mean, dtype=np.float32),
        "state_std": np.asarray(state_std, dtype=np.float32),
        "ft_mean": None if ft_mean is None else np.asarray(ft_mean, dtype=np.float32),
        "ft_std": None if ft_std is None else np.asarray(ft_std, dtype=np.float32),
        "symlog_temp": float(symlog_temp),
        "arm_type": arm_type,
        "gripper_action_relabel": bool(gripper_action_relabel),
        "state_normalization": bool(state_normalization),
        "action_normalization": bool(action_normalization),
    }


def _is_raw_image_dataset_key(key):
    return (
        key.startswith("observations/image")
        or key.startswith("next_observations/image")
    )


def _filter_dataset_keys(keys, load_raw_images):
    if load_raw_images:
        return keys
    return [key for key in keys if not _is_raw_image_dataset_key(key)]


def _add_selected_visual_observations(
    observations,
    next_observations,
    final_data,
    selected_views,
    load_raw_images=True,
):
    missing_dinov2_keys = []
    for view in selected_views:
        if load_raw_images:
            observations[view] = final_data[f'observations/{view}']
            next_observations[view] = final_data[f'next_observations/{view}']

        dinov2_obs_key = f'observations/dinov2_{view}'
        dinov2_next_key = f'next_observations/dinov2_{view}'
        if dinov2_obs_key in final_data:
            if dinov2_next_key not in final_data:
                raise KeyError(
                    f"Found '{dinov2_obs_key}' but missing '{dinov2_next_key}'. "
                    "Run precompute_dinov2_features.py on both observations and next_observations."
                )
            observations[f'dinov2_{view}'] = final_data[dinov2_obs_key]
            next_observations[f'dinov2_{view}'] = final_data[dinov2_next_key]
        elif not load_raw_images:
            missing_dinov2_keys.append(dinov2_obs_key)

    if missing_dinov2_keys:
        views = " ".join(selected_views)
        missing = ", ".join(missing_dinov2_keys)
        raise KeyError(
            "Pretrained DINOv2 encoder requires precomputed feature datasets, "
            f"but these keys were not found: {missing}. "
            "Run feature extraction first, for example: "
            "python scripts/precompute_features.py "
            "--dataset-dir <DATASET_DIR> "
            f"--views {views} "
            "--pretrained-source torchhub --pretrained-model small-reg --pool-grid 8"
        )


def load_dataset_dir(
    path,
    num_workers=0,
    state_normalization=True,
    action_normalization=True,
    gripper_action_relabel=True,
    symlog_temp=10.0,
    arm_type='right',
    norm_stats=None,
    return_norm_stats=False,
    load_raw_images=True,
):
    assert arm_type in ["left", "right", "dual", "head", "both", "both_front", "both_third"], "Invalid arm type"
    norm_stats = _normalize_norm_stats(norm_stats)
    
    # 1. Pre-compute dataset keys and final size.
    print("Step 1/3: Calculating total dataset size...")
    dataset_paths = sorted(glob.glob(os.path.join(path, '*.h*5')))
    if not dataset_paths:
        raise FileNotFoundError(f"No HDF5 files found in {path}")
    
    # Track valid files and total size.
    valid_dataset_paths = []
    total_size = 0
    all_dataset_keys = []
    
    # Use the first valid file to infer the data structure.
    example_file = None
    for path in dataset_paths:
        try:
            example_file = h5py.File(path, 'r')
            def find_keys(name, obj):
                if isinstance(obj, h5py.Dataset):
                    all_dataset_keys.append(name)
            example_file.visititems(find_keys)
            all_dataset_keys = _filter_dataset_keys(all_dataset_keys, load_raw_images)
            break
        except OSError:
            print(f"\n[warning] Skipping corrupted file '{path}'.")
    
    if example_file is None:
        raise ValueError("All dataset files are corrupted or unreadable.")

    shapes = {key: example_file[key].shape[1:] for key in all_dataset_keys}
    dtypes = {key: example_file[key].dtype for key in all_dataset_keys}
    example_file.close()

    # Scan all files and accumulate total size.
    for path in tqdm.tqdm(dataset_paths, desc="Scanning file sizes"):
        try:
            with h5py.File(path, 'r') as f:
                total_size += f['actions'].shape[0]
            valid_dataset_paths.append(path)
        except OSError as e:
            print(f"\n[warning] Failed to read file '{path}': {e}. Skipping.")
    
    dataset_paths = valid_dataset_paths
    if not dataset_paths:
        raise FileNotFoundError("No valid HDF5 dataset files found.")

    print(f"Total timesteps found: {total_size}")

    # 2. Pre-allocate final NumPy arrays.
    print("Step 2/3: Pre-allocating memory for the final dataset...")
    final_data = {
        key: np.empty((total_size, *shapes[key]), dtype=dtypes[key])
        for key in all_dataset_keys
    }

    workers = int(max(0, num_workers))
    if workers > 1:
        raise ValueError(
            "num_workers > 1 is not supported for HDF5 loading. "
            "Use num_workers=0 or 1."
        )
    mode_str = "sequential"
    print(f"Step 3/3: Loading data in {mode_str}...")

    tasks = []
    current_idx = 0
    for path in dataset_paths:
        with h5py.File(path, 'r') as f:
            size = f['actions'].shape[0]
            tasks.append((path, current_idx, size))
            current_idx += size

    if workers <= 1:
        CHUNK_SIZE = 16
        # Single-process sequential loading.
        from tqdm import tqdm as _tqdm
        with _tqdm(total=total_size, desc="Sequential Loading") as pbar:
            for (path, start_idx, size) in tasks:
                end_idx = start_idx + size
                # try:
                with h5py.File(path, 'r') as f:
                    for key in all_dataset_keys:
                        f[key].read_direct(final_data[key], np.s_[:], np.s_[start_idx:end_idx])
                        # dataset = f[key]
                        # dst = final_data[key]
                        # for i in range(0, size, CHUNK_SIZE):
                        #     chunk_end = min(i + CHUNK_SIZE, size)
                        #     dst[start_idx + i : start_idx + chunk_end] = dataset[i:chunk_end]
                pbar.update(size)
                # except Exception as e:
                #     print(f"\n[warning] Failed to process file '{path}': {e}")
    else:
        # Multiprocessing loading.
        from multiprocessing import Pool 
        with tqdm.tqdm(total=total_size, desc="Parallel Loading") as pbar:
            # Spawn only as many processes as needed.
            with Pool(processes=workers, initializer=init_worker, initargs=(final_data, all_dataset_keys)) as pool:
                for loaded_size in pool.imap_unordered(load_chunk, tasks):
                    pbar.update(loaded_size)

    # Select camera views according to arm_type.
    # 5. Rebuild the final train_dataset dictionary.
    observations = {
        # 'image_head': final_data['observations/image_head'],
        # 'image_front': final_data['observations/image_front'],
        'state': final_data['observations/state'],
    }
    next_observations = {
        # 'image_head': final_data['next_observations/image_head'],
        # 'image_front': final_data['next_observations/image_front'],
        'state': final_data['next_observations/state'],
    }

    VIEW_MAPPING = {
        "right": ["image_wrist_right"],
        "left": ["image_wrist_left"],
        "dual": ["image_wrist_right", "image_wrist_left"], 
        "head": ["image_head"],
        "both": ["image_head", "image_wrist_right"],
        "both_front": ["image_wrist_right", "image_wrist_left"],
        "both_third": ["image_wrist_right", "image_front"]
    }

    selected_views = VIEW_MAPPING.get(arm_type, [])

    _add_selected_visual_observations(
        observations,
        next_observations,
        final_data,
        selected_views,
        load_raw_images=load_raw_images,
    )

    train_dataset = {
        'observations': observations,
        'actions': final_data['actions'],
        'rewards': final_data['rewards'],
        'terminals': final_data['terminals'],
        'next_observations': next_observations,
    }
    state_norm = None
    ft_norm = None
    print("Dataset successfully merged.")
    # Add timeouts and masks in the expected dataset format.
    train_dataset['timeouts'] = train_dataset['terminals']
    train_dataset['masks'] = 1.0 - train_dataset['terminals']


    states = train_dataset['observations']['state']
    next_states = train_dataset['next_observations']['state']
    actions = train_dataset['actions']

    # DEBUG
    if "dual" in arm_type:
        pass
    elif arm_type == "left":
        states[:, 19:] = 0.0
        next_states[:, 19:] = 0.0
    else:
        states[:, :19] = 0.0
        next_states[:, :19] = 0.0

    state_mean = np.mean(states, axis=0)
    state_std = np.std(states, axis=0) + 1e-6
    state_mean, state_std = _resolve_norm_pair(
        norm_stats,
        "state_mean",
        "state_std",
        state_mean,
        state_std,
    )

    if gripper_action_relabel:
        gripper_actions_left = actions[:, 6]
        gripper_actions_right = actions[:, 13]
        
        gripper_states_left = states[:, 0]
        gripper_states_right = states[:, 19]
        
        # if action is 0, set gripper action to gripper_state
        # otherwise, set to action
        new_gripper_actions_left = np.where(np.abs(gripper_actions_left) < 0.9, (gripper_states_left > 0.95) * 2 - 1.0, gripper_actions_left)
        actions[:, 6] = new_gripper_actions_left
        new_gripper_actions_right = np.where(np.abs(gripper_actions_right) < 0.9, (gripper_states_right > 0.95) * 2 - 1.0, gripper_actions_right)
        actions[:, 13] = new_gripper_actions_right
    else:
        # Left gripper.
        actions[:, 6] = np.where(actions[:, 6] > 0.1, 1.0, 
                                np.where(actions[:, 6] < -0.1, -1.0, actions[:, 6]))

        # Right gripper.
        actions[:, 13] = np.where(actions[:, 13] > 0.1, 1.0, 
                                np.where(actions[:, 13] < -0.1, -1.0, actions[:, 13]))

    if state_normalization:
        train_dataset['observations']['state'] = (states - state_mean) / state_std
        train_dataset['next_observations']['state'] = (next_states - state_mean) / state_std
        state_norm = (state_mean, state_std)
    
    if action_normalization:
        if "dual" in arm_type:
            pass
        elif arm_type == "left":
            actions[:, 7:] = 0.0
        else:
            actions[:, :7] = 0.0

        # train_dataset['actions'] = (actions - action_mean) / action_std
        actions = symlog(actions, temperature=symlog_temp)
        # action_min = np.min(actions, axis=0)
        # action_max = np.max(actions, axis=0)
        # action_range = action_max - action_min
        # action_range_safe = np.where(action_range == 0.0, 1.0, action_range)

        # scaled_actions = (actions - action_min) / action_range_safe  # [0,1]
        # scaled_actions = scaled_actions * 2.0 - 1.0  # [-1,1]

        # action_norm = (action_min, action_range_safe)
    train_dataset['actions'] = actions
    resolved_norm_stats = _build_norm_stats(
        state_mean,
        state_std,
        symlog_temp=symlog_temp,
        arm_type=arm_type,
        gripper_action_relabel=gripper_action_relabel,
        state_normalization=state_normalization,
        action_normalization=action_normalization,
    )

    if return_norm_stats:
        return train_dataset, state_norm, resolved_norm_stats
    return train_dataset, state_norm

def load_ft_history_dataset_dir(
    path,
    num_workers=0,
    state_normalization=True,
    action_normalization=True,
    gripper_action_relabel=True,
    symlog_temp=10.0,
    arm_type='right',
    norm_stats=None,
    return_norm_stats=False,
    load_raw_images=True,
):
    assert arm_type in ["left", "right", "dual", "head", "both", "both_front", "both_third"], "Invalid arm type"
    norm_stats = _normalize_norm_stats(norm_stats)
    
    # 1. Pre-compute dataset keys and final size.
    print("Step 1/3: Calculating total dataset size...")
    dataset_paths = sorted(glob.glob(os.path.join(path, '*.h*5')))
    if not dataset_paths:
        raise FileNotFoundError(f"No HDF5 files found in {path}")
    
    # Track valid files and total size.
    valid_dataset_paths = []
    total_size = 0
    all_dataset_keys = []
    
    # Use the first valid file to infer the data structure.
    example_file = None
    for path in dataset_paths:
        try:
            example_file = h5py.File(path, 'r')
            def find_keys(name, obj):
                if isinstance(obj, h5py.Dataset):
                    all_dataset_keys.append(name)
            example_file.visititems(find_keys)
            all_dataset_keys = _filter_dataset_keys(all_dataset_keys, load_raw_images)
            break
        except OSError:
            print(f"\n[warning] Skipping corrupted file '{path}'.")
    
    if example_file is None:
        raise ValueError("All dataset files are corrupted or unreadable.")

    shapes = {key: example_file[key].shape[1:] for key in all_dataset_keys}
    dtypes = {key: example_file[key].dtype for key in all_dataset_keys}
    example_file.close()

    # Scan all files and accumulate total size.
    for path in tqdm.tqdm(dataset_paths, desc="Scanning file sizes"):
        try:
            with h5py.File(path, 'r') as f:
                total_size += f['actions'].shape[0]
            valid_dataset_paths.append(path)
        except OSError as e:
            print(f"\n[warning] Failed to read file '{path}': {e}. Skipping.")
    
    dataset_paths = valid_dataset_paths
    if not dataset_paths:
        raise FileNotFoundError("No valid HDF5 dataset files found.")

    print(f"Total timesteps found: {total_size}")

    # 2. Pre-allocate final NumPy arrays.
    print("Step 2/3: Pre-allocating memory for the final dataset...")
    final_data = {
        key: np.empty((total_size, *shapes[key]), dtype=dtypes[key])
        for key in all_dataset_keys
    }

    workers = int(max(0, num_workers))
    if workers > 1:
        raise ValueError(
            "num_workers > 1 is not supported for HDF5 loading. "
            "Use num_workers=0 or 1."
        )
    mode_str = "sequential"
    print(f"Step 3/3: Loading data in {mode_str}...")

    tasks = []
    current_idx = 0
    for path in dataset_paths:
        with h5py.File(path, 'r') as f:
            size = f['actions'].shape[0]
            tasks.append((path, current_idx, size))
            current_idx += size

    if workers <= 1:
        CHUNK_SIZE = 16
        # Single-process sequential loading.
        from tqdm import tqdm as _tqdm
        with _tqdm(total=total_size, desc="Sequential Loading") as pbar:
            for (path, start_idx, size) in tasks:
                end_idx = start_idx + size
                # try:
                with h5py.File(path, 'r') as f:
                    for key in all_dataset_keys:
                        f[key].read_direct(final_data[key], np.s_[:], np.s_[start_idx:end_idx])
                        # dataset = f[key]
                        # dst = final_data[key]
                        # for i in range(0, size, CHUNK_SIZE):
                        #     chunk_end = min(i + CHUNK_SIZE, size)
                        #     dst[start_idx + i : start_idx + chunk_end] = dataset[i:chunk_end]
                pbar.update(size)
                # except Exception as e:
                #     print(f"\n[warning] Failed to process file '{path}': {e}")
    else:
        # Multiprocessing loading.
        from multiprocessing import Pool 
        with tqdm.tqdm(total=total_size, desc="Parallel Loading") as pbar:
            # Spawn only as many processes as needed.
            with Pool(processes=workers, initializer=init_worker, initargs=(final_data, all_dataset_keys)) as pool:
                for loaded_size in pool.imap_unordered(load_chunk, tasks):
                    pbar.update(loaded_size)

    # Select camera views according to arm_type.
    # 5. Rebuild the final train_dataset dictionary.
    observations = {
        # 'image_head': final_data['observations/image_head'],
        # 'image_front': final_data['observations/image_front'],
        'state': final_data['observations/state'],
        'ft_history': final_data['observations/ft_history']
    }
    next_observations = {
        # 'image_head': final_data['next_observations/image_head'],
        # 'image_front': final_data['next_observations/image_front'],
        'state': final_data['next_observations/state'],
        'ft_history': final_data['next_observations/ft_history']
    }

    VIEW_MAPPING = {
        "right": ["image_wrist_right"],
        "left": ["image_wrist_left"],
        "dual": ["image_wrist_right", "image_wrist_left"], 
        "head": ["image_head"],
        "both": ["image_head", "image_wrist_right"],
        "both_front": ["image_wrist_right", "image_wrist_left"],
        "both_third": ["image_wrist_right", "image_front"]
    }

    selected_views = VIEW_MAPPING.get(arm_type, [])

    _add_selected_visual_observations(
        observations,
        next_observations,
        final_data,
        selected_views,
        load_raw_images=load_raw_images,
    )

    train_dataset = {
        'observations': observations,
        'actions': final_data['actions'],
        'rewards': final_data['rewards'],
        'terminals': final_data['terminals'],
        'next_observations': next_observations,
    }
    state_norm = None
    print("Dataset successfully merged.")
    # Add timeouts and masks in the expected dataset format.
    train_dataset['timeouts'] = train_dataset['terminals']
    train_dataset['masks'] = 1.0 - train_dataset['terminals']


    states = train_dataset['observations']['state']
    ft_history = train_dataset['observations']['ft_history']
    next_states = train_dataset['next_observations']['state']
    next_ft_history = train_dataset['next_observations']['ft_history']
    actions = train_dataset['actions']

    # DEBUG
    if "dual" in arm_type:
        pass
    elif arm_type == "left":
        states[:, 19:] = 0.0
        next_states[:, 19:] = 0.0
    else:
        states[:, :19] = 0.0
        next_states[:, :19] = 0.0

    state_mean = np.mean(states, axis=0)
    state_std = np.std(states, axis=0) + 1e-6
    state_mean, state_std = _resolve_norm_pair(
        norm_stats,
        "state_mean",
        "state_std",
        state_mean,
        state_std,
    )

    ft_mean = np.mean(ft_history, axis=(0, 1))
    ft_std = np.std(ft_history, axis=(0, 1)) + 1e-6
    ft_mean, ft_std = _resolve_norm_pair(
        norm_stats,
        "ft_mean",
        "ft_std",
        ft_mean,
        ft_std,
    )

    if gripper_action_relabel:
        gripper_actions_left = actions[:, 6]
        gripper_actions_right = actions[:, 13]
        
        gripper_states_left = states[:, 0]
        gripper_states_right = states[:, 19]
        
        # if action is 0, set gripper action to gripper_state
        # otherwise, set to action
        new_gripper_actions_left = np.where(np.abs(gripper_actions_left) < 0.9, (gripper_states_left > 0.95) * 2 - 1.0, gripper_actions_left)
        actions[:, 6] = new_gripper_actions_left
        new_gripper_actions_right = np.where(np.abs(gripper_actions_right) < 0.9, (gripper_states_right > 0.95) * 2 - 1.0, gripper_actions_right)
        actions[:, 13] = new_gripper_actions_right
    else:
        # Left gripper.
        actions[:, 6] = np.where(actions[:, 6] > 0.1, 1.0, 
                                np.where(actions[:, 6] < -0.1, -1.0, actions[:, 6]))

        # Right gripper.
        actions[:, 13] = np.where(actions[:, 13] > 0.1, 1.0, 
                                np.where(actions[:, 13] < -0.1, -1.0, actions[:, 13]))

    if state_normalization:
        train_dataset['observations']['state'] = (states - state_mean) / state_std
        train_dataset['next_observations']['state'] = (next_states - state_mean) / state_std
        state_norm = (state_mean, state_std)

        train_dataset['observations']['ft_history'] = (ft_history - ft_mean) / ft_std
        train_dataset['next_observations']['ft_history'] = (next_ft_history - ft_mean) / ft_std
        ft_norm = (ft_mean, ft_std)
    
    if action_normalization:
        if "dual" in arm_type:
            pass
        elif arm_type == "left":
            actions[:, 7:] = 0.0
        else:
            actions[:, :7] = 0.0

        # train_dataset['actions'] = (actions - action_mean) / action_std
        actions = symlog(actions, temperature=symlog_temp)
        # action_min = np.min(actions, axis=0)
        # action_max = np.max(actions, axis=0)
        # action_range = action_max - action_min
        # action_range_safe = np.where(action_range == 0.0, 1.0, action_range)

        # scaled_actions = (actions - action_min) / action_range_safe  # [0,1]
        # scaled_actions = scaled_actions * 2.0 - 1.0  # [-1,1]

        # action_norm = (action_min, action_range_safe)
    train_dataset['actions'] = actions
    resolved_norm_stats = _build_norm_stats(
        state_mean,
        state_std,
        ft_mean=ft_mean,
        ft_std=ft_std,
        symlog_temp=symlog_temp,
        arm_type=arm_type,
        gripper_action_relabel=gripper_action_relabel,
        state_normalization=state_normalization,
        action_normalization=action_normalization,
    )

    if return_norm_stats:
        return train_dataset, state_norm, ft_norm, resolved_norm_stats
    return train_dataset, state_norm, ft_norm
