<div align="center">

# Cross-Conditioned Force-Action Flows<br>for Contact-Rich Manipulation

## CoFA

**Joint generation of robot actions and future force/torque representations**

Yejun Kim<sup>1</sup>, Sunyub Kim<sup>1</sup>, Chanyong Heo<sup>1</sup>, Yusung Kim<sup>1,2&#42;</sup><br>
<sup>1</sup> Department of Artificial Intelligence, Sungkyunkwan University &nbsp; <sup>2</sup> PLAIF<br>
<sup>&#42;</sup> Corresponding author

![AAAI 2027 Main Technical Track](https://img.shields.io/badge/AAAI_2027-Main_Technical_Track-214C8D)
[![License – Noncommercial research and education](https://img.shields.io/badge/License-Noncommercial_Research_%26_Education-285A55)](#license)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![JAX 0.11.0](https://img.shields.io/badge/JAX-0.11.0-8257C6)
![Flax 0.12.8](https://img.shields.io/badge/Flax-0.12.8-147D78)

[Paper (PDF)](https://mik-nuj.github.io/CoFA-project/CoFA.pdf?v=4dd4dc76d7c1) · **[Project Page](https://mik-nuj.github.io/CoFA-project/)** · [Robot Videos](https://mik-nuj.github.io/CoFA-project/#tasks)

<a href="https://mik-nuj.github.io/CoFA-project/">
  <img src="docs/project-page-qr.svg" width="164" height="164" alt="Scan or click to open the CoFA project page">
</a>

[Install](#quick-start) · [Data](#data-format) · [Train](#training-on-a-full-task) · [Inference](#2-run-offline-inference) · [Citation](#citation) · [License](#license)

</div>

CoFA is a JAX/Flax policy for contact-rich robot manipulation. It jointly generates an action chunk and a latent representation of future force/torque (F/T) observations. At each integration step, the action flow and the future-F/T flow condition on each other's current state. At every step, a soft router uses the current F/T features, the evolving future-F/T latent, and both flow times to weight the action experts.

![CoFA architecture showing the camera, proprioception, and F/T encoders, the two cross-conditioned flows, and the action mixture of experts.](docs/cofa-architecture.webp)

This repository includes the policy, data converter, training and offline inference scripts, and **one USB insertion demonstration**. The full training datasets, trained CoFA checkpoints, external baselines, and lab-specific robot control software are outside this release.

> **Real-robot deployment** requires low-level compliance control suited to the robot and task. In our experiments, a 100 Hz admittance controller used force/torque feedback while the robot executed CoFA actions at 10 Hz. You must provide the controller and robot interface separately.
## Quick start

The example was tested on Linux with Python 3.12 and CPU JAX. Git is needed to install the pinned FlaxModels revision.

```bash
git clone https://github.com/mik-nuj/CoFA.git
cd CoFA
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The default visual encoder downloads ImageNet ResNet-18 weights on first use and caches them under `~/.cache/cofa/`. Allow about 605 MiB for the example checkpoint. The first JAX update includes compilation time.

### 1. Train for one step

```bash
python scripts/train_cofa.py \
  --data-dir data/example_hdf5/USB \
  --save-dir runs/usb-smoke \
  --steps 1 --batch-size 2 \
  --log-interval 1 --save-interval 1
```

The run writes `params_1.pkl`, `config.json`, and `normalization.npz` to `runs/usb-smoke/`. Keep these files together. The example checks that training and checkpointing work. Reproducing the real-robot results requires the full demonstrations and evaluation setup.

### 2. Run offline inference

```bash
python scripts/infer_cofa.py \
  --checkpoint runs/usb-smoke/params_1.pkl \
  --data-dir data/example_hdf5/USB \
  --output runs/usb-smoke/actions.npz \
  --num-samples 2
```

Inference samples observations from HDF5 and reuses the training run's state and F/T statistics. Both flows start from Gaussian noise. The future-F/T latent stays inside the policy. The script saves normalized action chunks and sends no commands to a robot.

| Array | Shape in this example | Meaning |
| --- | --- | --- |
| `actions` | `(2, 35)` | Five 7D actions for the active right arm |
| `padded_actions` | `(2, 70)` | Five 14D actions in the padded dual-arm layout |

```python
import numpy as np

with np.load("runs/usb-smoke/actions.npz") as result:
    right = result["actions"].reshape(2, 5, 7)
    padded = result["padded_actions"].reshape(2, 5, 14)
    assert np.isfinite(right).all()
    np.testing.assert_array_equal(right, padded[..., 7:14])
```

## Data format

The [USB example](data/example_hdf5/USB) is available under the [USB data license](data/LICENSE). It contains **143 consecutive transitions** in two ordered HDF5 files. Keep both parts in the same directory. The loader concatenates them in filename order, and the episode ends at the last transition of the second file. No manual merge or preprocessing is needed.

The following shapes describe one transition. The same observation keys appear under `next_observations/`.

| HDF5 key | Shape | Contents |
| --- | --- | --- |
| `observations/image_front` | `(128, 128, 3)` | Front RGB image |
| `observations/image_wrist_right` | `(128, 128, 3)` | Right wrist RGB image |
| `observations/state` | `(38,)` | 19 state values per arm, left then right |
| `observations/ft_history` | `(10, 6)` | Ten six-axis F/T samples per control frame |
| `actions` | `(14,)` | 7 action values per arm, left then right |
| `rewards`, `terminals` | `(1,)` each | Reward and episode-end flag |

The default `both_third` configuration uses the front and right wrist cameras. One 10 Hz observation contains ten F/T readings at 100 Hz. During training, the sampler builds the future-F/T target from the next five control frames. It repeats the terminal transition at episode boundaries and masks padded action steps.

### Convert your own demonstrations

Use trusted pickle files for demonstrations and checkpoints. Each raw `.pkl` file should contain a list of transitions with `observations`, `next_observations`, `actions`, `rewards`, `dones`, and `infos`. The converter uses `infos["succeed"]` to split successful episodes. Each observation contains `front_cam` and `right_wrist_cam` with shape `(1, H, W, 3)`, `state` with 38 values, and `right_force_history` with shape `(1, 10, 6)`.

```bash
python scripts/preprocess_qc_ft_history.py \
  --input-dir /path/to/raw/USB \
  --output-dir data/USB \
  --resize
```

Use distinct input filenames. The converter writes one HDF5 file per input stem into a single directory.

## Training on a full task

For USB insertion, point the training script to your converted demonstrations.

```bash
python scripts/train_cofa.py \
  --data-dir data/USB \
  --save-dir runs/usb \
  --steps 30000 --batch-size 128 \
  --horizon 5 --arm-type both_third --seed 0
```

The default model uses a 128D GRU representation for F/T, an EMA target encoder (new-encoder weight 0.005), two action experts, a future-flow loss weight of 0.5, and ten integration steps. Training samples the two flow times independently. Inference advances the two states together.

The [four-task runner](scripts/run_4task_40_check.sh) trains a separate policy for each task. Set all four dataset paths. Use `MODE=smoke` for a short check or `MODE=full` for the schedules in [Results on the real robot](#results-on-the-real-robot).

```bash
DATA_USB_40=data/USB \
DATA_BOX_40=data/Box \
DATA_WIPING_40=data/Wiping \
DATA_BNC_40=data/BNC \
MODE=full bash scripts/run_4task_40_check.sh
```

## Results on the real robot

We trained one policy per task with 40 demonstrations and evaluated each final checkpoint on 20 trials. CoFA completed **66 of 80 trials (82.5%)**, 26.25 percentage points above ForceFlow (Table 1).

In the [controlled comparison](https://mik-nuj.github.io/CoFA-project/#controlled-results-table) (Table 2), Joint Flow reached 45.0%, CoFA with a dense actor (w/o MoE) reached 65.0%, and full CoFA (w/ MoE) reached 82.5%. The project page includes the [evaluation protocol](https://mik-nuj.github.io/CoFA-project/#protocol), [contact metrics](https://mik-nuj.github.io/CoFA-project/#contact-results-table), and [robustness results](https://mik-nuj.github.io/CoFA-project/#robustness).

## Code guide

| File | Role |
| --- | --- |
| [agents/cofa_agent.py](agents/cofa_agent.py) | Flow matching objectives, training update, and coupled inference |
| [utils/networks.py](utils/networks.py) | Future-F/T predictor, AdaLN blocks, and mixture-of-experts actor |
| [utils/encoders.py](utils/encoders.py) | Camera and state encoders |
| [utils/datasets.py](utils/datasets.py) | Sequence sampling, F/T windows, and boundary masks |
| [utils/datasets_loader.py](utils/datasets_loader.py) | HDF5 loading, normalization, and action transforms |
| [scripts/](scripts/) | Data conversion, training, and offline inference |

## License

The [original CoFA code](LICENSE) and [USB example data](data/LICENSE) are available for **noncommercial research and education**. You may reproduce experiments, modify the code, process the data, train and evaluate models, and publish your findings for those purposes.

Commercial use (including commercial model training) and redistribution of the covered code or data, including modified versions, require prior written permission from the relevant rights holders. You can link to this repository. GitHub viewing and forking rights and other applicable exceptions remain in effect.

See the [third-party notices](THIRD_PARTY_NOTICES.md) for components with separate terms. The research licenses do not cover the paper, figures or videos. For permission inquiries, contact the corresponding author listed in the [paper](https://mik-nuj.github.io/CoFA-project/CoFA.pdf).

## Citation

If you use CoFA in your research, please cite the paper.

```bibtex
@inproceedings{kim2027cofa,
  title     = {Cross-Conditioned Force-Action Flows for Contact-Rich Manipulation},
  author    = {Kim, Yejun and Kim, Sunyub and Heo, Chanyong and Kim, Yusung},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgments

This work was partly supported by the National Research Foundation of Korea (NRF) (No. RS-2024-00348376), by the Institute of Information & Communications Technology Planning & Evaluation (IITP) (No. RS-2025-02218768, No. RS-2019-II190421), by the National IT Industry Promotion Agency (NIPA) (No. RS-2026-25621569), and by the Industrial Technology Innovation Program (No. RS-2025-25448266) funded by the Korea government (MSIT), the Ministry of Trade, Industry & Energy (MOTIE) and Korea Evaluation Institute of Industrial Technology (KEIT). We also gratefully acknowledge the technical support provided by PLAIF.
