# Model artifacts

## Checkpoint included in this repository

The project fine-tuned checkpoint is stored with Git LFS. The training images are not included.

| Artifact | Size in bytes | SHA-256 | Source and license |
| --- | ---: | --- | --- |
| `moduleDeepfake/weights/dinov2_frequency_selected.keras` | 580474368 | `4fff543e2a64ed2c0a28447bf393b4fe54c554479273b088a79cc5fc1a0df9d2` | Project fine-tuned DINOv2 ViT-B/14 + block-DCT checkpoint. Upstream DINOv2 is Apache-2.0. See [DINOv2](https://github.com/facebookresearch/dinov2) and `licenses/APACHE-2.0.txt`. |

## Other model weights

These trial weights are not copied into this repository. Their public source cards are listed below.

| Model | Source | License stated by source |
| --- | --- | --- |
| DFDS EfficientNet-B2 | [ThinothW/DFDS-EfficientNet-B2-Deepfake-Detection-Engine](https://huggingface.co/ThinothW/DFDS-EfficientNet-B2-Deepfake-Detection-Engine) | Apache-2.0 |
| GenD DINOv3 ViT-L/16 | [yermandy/GenD_DINOv3_L](https://huggingface.co/yermandy/GenD_DINOv3_L) | MIT, with upstream DINOv3 license terms |
| Detectra v3 | [TensorFold/detectra-v1](https://huggingface.co/TensorFold/detectra-v1) | MIT |

Weights obtained from these sources should be placed at the paths configured by their adapters. Source dataset terms remain separate from model-weight licenses.
