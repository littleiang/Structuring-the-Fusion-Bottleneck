# Structuring the Fusion Bottleneck: Cluster-Guided Self-Supervision for Audio-Visual Early Fusion

<p align="center">
  <img src="framework.png" width="90%">
</p>

This is the official repository for the paper accepted at **AAAI 2027**.

**Authors**: Chenbo Shi\*, Huajin Jiang\*, Changsheng Zhu (Corresponding Author), Chun Zhang

(\* Equal contribution)

The model is referred to as **PCS-MAE** (Prototype-Clustered Structuring MAE) in this codebase.

## Overview

Audio-visual early-fusion masked autoencoders aggregate cross-modal semantics into a small set of fusion tokens. These tokens form a learnable bottleneck between two unimodal backbones and carry the most transferable semantics, yet current pretraining supervises them only indirectly through pixel reconstruction.

The obvious remedy is pairwise contrastive alignment on the bottleneck. We show that this **fails structurally**: the two modal summaries are already mutually coupled, so the objective saturates within the first epoch and provides no gradient. Early fusion instead needs dataset-level semantic structure.

We introduce **cluster-guided bottleneck supervision**: the modal summaries are assigned to shared global prototypes under an equipartition constraint that prevents degenerate collapse by design. Adding this objective naively drains the unimodal backbones through modality competition. We remove it with a **gradient-isolated fusion stream** that structures the bottleneck without back-propagating into the backbones.

The resulting representation sharpens spatial fusion semantics, yielding large gains on dense audio-visual tasks. On **AVSBench semantic segmentation** our method achieves the best reported results on all three splits.

## Key Contributions

1. **Bottleneck Analysis**: We identify that the fusion bottleneck of an audio-visual early-fusion MAE is its most semantic component yet receives no direct supervision, and show that pairwise alignment objectives fail here because the two streams are already coupled and in-batch negatives are trivial.

2. **Cluster-Guided Bottleneck Supervision**: A swapped-prediction objective over learnable prototypes with a Sinkhorn equipartition constraint that enforces prototype diversity and prevents the saturation that defeats pairwise alignment.

3. **Gradient Isolation**: A parallel detached fusion stream that confines the bottleneck gradient to fusion parameters and removes the modality competition that otherwise drains the unimodal backbones. Forward information flow is preserved; only the backward path is cut.

4. **State-of-the-Art on Dense AV Tasks**: Bottleneck structuring sharpens spatial fusion semantics, producing large gains on dense audio-visual tasks and achieving the best reported results on AVSBench.

## Code Availability

The full training and evaluation code will be released after the AAAI 2027 conference. Stay tuned for updates.

If you need early access or have any questions, please contact: **202483230008@sdust.edu.cn**

## Installation

```bash
pip install -r requirements.txt
```

**Requirements**: Python 3.10+, PyTorch 2.4.1, CUDA 11.8. See `requirements.txt` for full dependencies.

## Data Preparation

### VGGSound (pretraining + classification)

Download VGGSound from the [official source](https://www.robots.ox.ac.uk/~vgg/data/vggsound/) and organize as:
```
data/vggsound/
  train/
    <video_id>.mp4
    ...
  test/
    <video_id>.mp4
    ...
```

### AVSBench (segmentation evaluation)

Download [AVSBench](https://github.com/OpenNLPLab/AVSBench) S4/MS3/AVSS splits and preprocess:
```bash
python prepare_avsbench_s4.py --src <path_to_s4_data> --meta <path_to_s4_meta.csv> --dst data/avsbench_s4
```

### Other Datasets

- [Flickr-SoundNet](https://github.com/ardasnck/learning_to_localize_sound_source) — Sound source localization
- [VGG-SS](https://www.robots.ox.ac.uk/~vgg/research/lvs/) — Sound source localization
- [MUSIC-Duet](https://github.com/rhgao/co-separation) — Audio-visual source separation

### Pretrained Backbone Weights

Download and place in `assets/models/`:
- MAE ViT-B (ImageNet): `vit_base_mae_in1k.pth`
- AudioMAE ViT-B (AudioSet-2M): `vit_base_audiomae_as2m.pth`

## Pretraining

Full method (cluster supervision + gradient isolation + cross-modal reconstruction):
```bash
PYTHONPATH=. python launcher.py --config-name=pcs_mae \
  job_name=pretrain_full \
  data.dataset=vggsound data.data_path=data/vggsound \
  model.align_mode=prototype \
  model.align_weight=0.05 \
  model.align_isolate=True \
  model.num_prototypes=256 \
  model.sinkhorn_eps=0.05 \
  model.sinkhorn_iters=3 \
  model.student_temp=0.1 \
  model.mask_priming=True \
  model.mask_strategy=mi_guided \
  model.cross_modal_recon_weight=0.3 \
  opt.epochs=200 opt.batch_size=256 opt.blr=1.5e-4 \
  env.ngpu=1 env.seed=0
```

Baseline (reconstruction only):
```bash
PYTHONPATH=. python launcher.py --config-name=pcs_mae \
  job_name=pretrain_baseline \
  data.dataset=vggsound data.data_path=data/vggsound \
  model.align_mode=none \
  model.align_weight=0.0 \
  model.mask_priming=False \
  model.mask_strategy=random \
  model.cross_modal_recon_weight=0.0 \
  opt.epochs=200 opt.batch_size=256 opt.blr=1.5e-4 \
  env.ngpu=1 env.seed=0
```

## Downstream Evaluation

### Audio-Visual Segmentation (AVSBench)
```bash
PYTHONPATH=. python launcher.py --config-name=avsegm \
  job_name=avsegm_ms3 \
  data.dataset=avsbench_ms3 data.data_path=data/avsbench_ms3 \
  pretrain_job_name=pretrain_full \
  opt.epochs=50 opt.batch_size=16 opt.blr=5e-4 \
  env.ngpu=1
```

### Source Separation (VGG-Instruments)
```bash
PYTHONPATH=. python launcher.py --config-name=avsrcsep \
  job_name=avsrcsep \
  data.dataset=vggsound_music data.data_path=data/vggsound \
  pretrain_job_name=pretrain_full \
  opt.epochs=300 opt.batch_size=16 opt.blr=3e-4 \
  env.ngpu=1
```

### Audio Event Classification (VGGSound)
```bash
# Linear probe
PYTHONPATH=. python launcher.py --config-name=linprobe \
  job_name=linprobe \
  data.dataset=vggsound data.data_path=data/vggsound \
  pretrain_job_name=pretrain_full \
  opt.epochs=50 opt.batch_size=256 opt.blr=1e-3 \
  env.ngpu=1
```

### Sound Source Localization (Flickr-SoundNet)
```bash
PYTHONPATH=. python eval_localization.py \
  --data_path data/flickr_soundnet \
  --checkpoint checkpoints/pretrain_full/checkpoint.pth \
  --output_dir results/localization
```

## Project Structure

```
├── configs/                # Hydra configuration files
│   └── pcs_mae.yaml        # Main pretraining config
├── models/
│   ├── avmae.py            # Main pretraining model (MAE + clustering + CRE)
│   ├── pcs_mae.py          # Early-fusion encoder with gradient isolation
│   ├── fusion_blocks.py    # Factorized fusion token attention
│   ├── avsegm.py           # Segmentation downstream head
│   ├── avsrcsep.py         # Source separation downstream head
│   ├── classifier.py       # Classification downstream head
│   └── vits.py             # ViT backbone definitions
├── util/                   # Utilities (transforms, distributed, scheduling)
├── metadata/               # Dataset split files
├── train.py                # Pretraining worker
├── eval_avsegm.py          # Segmentation evaluation worker
├── eval_avsrcsep.py        # Source separation evaluation worker
├── eval_linprobe.py        # Linear probe evaluation worker
├── eval_finetune.py        # Fine-tuning evaluation worker
├── eval_localization.py    # Sound source localization evaluation
├── launcher.py             # Hydra job launcher
├── datasets.py             # Dataset loading
└── requirements.txt        # Python dependencies
```

## Key Implementation Details

| Component | Location |
|-----------|----------|
| Cluster supervision | `models/avmae.py` → `fusion_align_loss()` |
| Gradient isolation | `models/pcs_mae.py` → `forward()` with `return_align_fusion=True` |
| MI-guided masking | `models/avmae.py` → `mi_guided_masking()` |
| Cross-modal mask priming | `models/avmae.py` → `forward()` decoder section |

## Reproducibility

- All experiments use random seed 0
- Hardware: 1x NVIDIA A800 (80GB)
- Software: PyTorch 2.4.1, CUDA 11.8
- Pretraining time: ~53 GPU-hours (200 epochs)

## Citation

If you find this work useful, please consider citing:

```bibtex
@inproceedings{shi2027structuring,
  title={Structuring the Fusion Bottleneck: Cluster-Guided Self-Supervision for Audio-Visual Early Fusion},
  author={Shi, Chenbo and Jiang, Huajin and Zhu, Changsheng and Zhang, Chun},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year={2027}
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
