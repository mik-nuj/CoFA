# Third-party notices

The [CoFA software license](LICENSE) covers the project's original contributions. The following terms continue to apply to the corresponding third-party portions, including where they appear alongside CoFA code.

## DeepMind image augmentation

[utils/jax_aug.py](utils/jax_aug.py) includes code from [BYOL augmentation utilities](https://github.com/google-deepmind/deepmind-research/blob/master/byol/utils/augmentations.py).

Copyright 2020 DeepMind Technologies Limited.

The original portions are licensed under the [Apache License, Version 2.0](LICENSES/Apache-2.0.txt). The CoFA version adds batch cropping and color augmentation for stacked robot observations. The file retains the original notice.

## Machine learning utilities

Portions of [utils/flax_utils.py](utils/flax_utils.py), [utils/networks.py](utils/networks.py), [utils/encoders.py](utils/encoders.py) and [utils/datasets.py](utils/datasets.py) share implementation code with the following MIT-licensed projects. These include module and training-state helpers, network layers, image encoders and dataset utilities.

- [OGBench](https://github.com/seohongpark/ogbench) · Copyright (c) 2024 OGBench Authors · [MIT license](LICENSES/OGBench-MIT.txt)
- [FQL](https://github.com/seohongpark/fql) · Copyright (c) 2025 FQL Authors · [MIT license](LICENSES/FQL-MIT.txt)

## External dependencies

Packages installed from [requirements.txt](requirements.txt) and separately downloaded pretrained weights retain their own terms. Review those terms for your intended use.
