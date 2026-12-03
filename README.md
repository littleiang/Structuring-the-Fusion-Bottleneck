# DeepAVFusion: Deep Audio-Visual Early Fusion with Factorized Multimodal Interactions

<p align="center">
  <img src="assets/framework.png" width="90%">
</p>

## Overview

**DeepAVFusion** is a self-supervised audio-visual pre-training framework that enables deep cross-modal interaction through factorized fusion tokens inserted at every layer of dual Vision Transformer (ViT) encoders. Unlike prior methods that fuse audio and visual modalities only at the output level, DeepAVFusion injects a compact set of learnable fusion tokens into each transformer layer, enabling fine-grained, layer-wise information exchange between modalities while preserving unimodal representation capacity.

The framework combines four complementary pre-training objectives:
- **Masked Audio-Visual Reconstruction** with separate image and audio MAE decoders
- **Mutual-Information-Guided Masking** that prioritizes semantically salient patches
- **Cross-Modal Patch Prediction** via feature regression from one modality to the other
- **Bottleneck Prototype Alignment** using Sinkhorn-based optimal transport on fusion tokens

## Key Contributions

1. **Factorized Multimodal Interaction (FMI) Blocks**: A lightweight fusion mechanism that decomposes cross-modal attention into three token groups — shared multimodal tokens, image-aggregation tokens, and audio-aggregation tokens — enabling efficient yet expressive layer-wise fusion with minimal computational overhead.

2. **Mutual-Information-Guided Masking**: An adaptive masking strategy guided by cross-modal mutual information, which preferentially masks patches with high audio-visual correspondence, encouraging the model to learn semantically meaningful reconstructions.

3. **Cross-Modal Mask-Token Priming**: A mechanism that initializes masked patch tokens using information from the other modality, providing richer reconstruction targets than standard learnable mask tokens.

4. **Bottleneck Prototype Alignment**: An alignment objective operating on the fusion bottleneck tokens via Sinkhorn-based optimal transport, encouraging the emergence of shared audio-visual prototypes without collapsing unimodal representations.

## Architecture

DeepAVFusion consists of:
- **Dual ViT Encoders**: Separate image (MAE-pretrained) and audio (AudioMAE-pretrained) ViT-Base backbones
- **Factorized Fusion Tokens**: 16 shared + 8 image-aggregation + 8 audio-aggregation tokens inserted at every transformer layer
- **MAE Decoders**: Independent decoders for image (75% masking) and audio (80% masking) reconstruction
- **EMA Teacher**: An exponential moving average teacher network for MI-guided masking and cross-modal prediction targets

## Downstream Tasks

The pre-trained DeepAVFusion encoder supports a wide range of audio-visual downstream tasks:

| Task | Dataset | Metric |
|------|---------|--------|
| Audio-Visual Classification | VGGSound | Accuracy |
| Sound Source Localization | Flickr-SoundNet / VGG-SS | CIoU, AUC |
| Audio-Visual Segmentation | AVSBench (S4 / AVSS) | mIoU, F-score |
| Audio-Visual Source Separation | VGGSound-Music / MUSIC-Duet | SDR, SIR, SAR |
| Audio-Visual Synchronization | VGGSound | Accuracy |

## Installation

```bash
conda env create -f requirements.yml
conda activate efav
```

**Dependencies**: Python 3.10, PyTorch 2.0.1, CUDA 11.8, timm 0.9.2, hydra-core 1.3.2, torchaudio 2.0.2, and others listed in `requirements.yml`.

## Code Availability

The full training and evaluation code will be released upon acceptance and presentation at the conference. Stay tuned for updates.

If you need early access or have any questions, feel free to contact us:

**Email**: 202483230008@sdust.edu.cn

## Data Preparation

DeepAVFusion is pre-trained on **VGGSound** and evaluated on the following benchmarks:

- [VGGSound](https://www.robots.ox.ac.uk/~vgg/data/vggsound/) — Audio-visual classification and pre-training
- [Flickr-SoundNet](https://github.com/ardasnck/learning_to_localize_sound_source) — Sound source localization
- [VGG-SS](https://www.robots.ox.ac.uk/~vgg/research/lvs/) — Sound source localization
- [AVSBench](https://github.com/OpenNLPLab/AVSBench) — Audio-visual segmentation (S4 & AVSS)
- [MUSIC-Duet](https://github.com/rhgao/co-separation) — Audio-visual source separation

## Project Structure

```
DeepAVFusion-v3/
├── models/
│   ├── deepavfusion.py       # DeepAVFusion encoder with factorized fusion
│   ├── avmae.py              # AVMAE pre-training framework
│   ├── fusion_blocks.py      # Factorized multimodal interaction blocks
│   ├── vits.py               # Vision Transformer backbones
│   ├── swin.py               # Swin Transformer decoder blocks
│   ├── avsegm.py             # Audio-visual segmentation head
│   ├── avsrcsep.py           # Audio-visual source separation head
│   └── classifier.py         # Classification head
├── configs/                  # Hydra configuration files
│   ├── deepavfusion.yaml     # Pre-training config
│   ├── linprobe.yaml         # Linear probing config
│   ├── finetune.yaml         # Fine-tuning config
│   ├── avsegm.yaml           # AV segmentation config
│   ├── avsrcsep.yaml         # AV source separation config
│   └── avsync.yaml           # AV synchronization config
├── metadata/                 # Dataset split files
├── util/                     # Utilities (data, transforms, etc.)
├── train.py                  # Pre-training script
├── eval_linprobe.py          # Linear probing evaluation
├── eval_finetune.py          # Fine-tuning evaluation
├── eval_localization.py      # Sound source localization evaluation
├── eval_avsegm.py            # AV segmentation evaluation
├── eval_avsrcsep.py          # AV source separation evaluation
├── launcher.py               # Distributed training launcher
└── requirements.yml          # Conda environment
```

## Citation

If you find this work useful, please consider citing:

```bibtex
@inproceedings{deepavfusion2025,
  title={DeepAVFusion: Deep Audio-Visual Early Fusion with Factorized Multimodal Interactions},
  author={},
  booktitle={},
  year={2025}
}
```

## Acknowledgements

This codebase builds upon several excellent open-source projects:
- [MAE](https://github.com/facebookresearch/mae) — Masked Autoencoders
- [AudioMAE](https://github.com/facebookresearch/AudioMAE) — Audio Masked Autoencoders
- [timm](https://github.com/huggingface/pytorch-image-models) — PyTorch Image Models

## Contact

For questions, collaborations, or early code access requests, please contact:

**Email**: 202483230008@sdust.edu.cn

## License

This project is released under the [MIT License](LICENSE).


