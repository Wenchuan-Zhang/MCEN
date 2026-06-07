# MCEN — Mamba-based Prediction of Pathological Complete Response in Breast Cancer

Code accompanying the paper:

> **Deep learning prediction of pathological complete response in breast cancer using Mamba architecture**
> *npj Digital Medicine*, 2026.

<p align="center">
  <a href="https://www.nature.com/articles/s41746-026-02849-2">
    <img src="https://img.shields.io/badge/Paper-npj%20Digital%20Medicine-b31b1b?style=for-the-badge" alt="Read the paper">
  </a>
</p>

<p align="center">
  <img src="figures/figure1.png" width="620" alt="MCEN overview">
</p>

MCEN estimates the probability of **pathological complete response (pCR)** to neoadjuvant therapy from a single H&E whole-slide image (WSI). Each slide is represented as a sequence of patch-level features extracted by a pathology foundation model. At its core, MCEN couples a dedicated **context re-embedding module** with a **selective state-space (Mamba) aggregator**: the re-embedding module re-organizes and enriches the patch tokens before they are scanned by the state-space model, and the two are optimized jointly to produce the slide-level pCR prediction. It is this coupling — rather than any single off-the-shelf block — that defines the MCEN design. This repository contains the code needed to **set up the environment, prepare the data, and train the model**.

---

## Repository layout

```
MCEN/
├── main.py            # Training entry point (k-fold cross-validation)
├── src/               # dataloader, MambaMIL aggregator, metric & I/O helpers
├── modules/           # Aggregators and the re-embedding encoder (rrt, attmil, clam, ...)
├── mamba/             # Vendored mamba_ssm CUDA kernels (`pip install -e mamba`)
├── utils/             # Generic utilities
└── config/            # mcen_conch.yml model configuration
```

The clinical label/split CSVs are intentionally **not** distributed here to protect patient privacy; the expected format is described in [Data preparation](#data-preparation).

---

## Installation

Training relies on [Mamba](https://github.com/state-spaces/mamba) selective state-space kernels, which need an NVIDIA GPU and a CUDA toolkit that matches your PyTorch build.

```bash
# 1) Create an isolated environment
conda create -n mcen python=3.10 -y
conda activate mcen

# 2) Install PyTorch for your CUDA version (example: CUDA 12.1)
pip install torch==2.1.* torchvision --index-url https://download.pytorch.org/whl/cu121

# 3) Build the Mamba kernels
pip install causal-conv1d>=1.1.0
pip install -e mamba        # compiles the vendored mamba_ssm package

# 4) Install the remaining dependencies
pip install -r requirements.txt
```

If the kernel build fails, confirm that `nvcc --version` agrees with your PyTorch CUDA version and that `CUDA_HOME` points to the right toolkit.

---

## Data preparation

MCEN trains on **pre-extracted patch features**, so raw slides do not need to be loaded during training.

1. **Tiling.** Segment tissue and cut each WSI into patches (we follow the [CLAM](https://github.com/mahmoodlab/CLAM) protocol with Macenko stain normalization, e.g. 448 px at level 1 for CONCH features).
2. **Feature extraction.** Encode every patch with a pathology foundation model and store one feature file per slide as `dataset_root/<slide_id>.{h5,pt}`. Set `--input_dim` to the encoder's feature width:

   | Encoder    | `--input_dim` |
   |------------|---------------|
   | CONCH      | 512           |
   | UNI        | 1024          |
   | CTransPath | 768           |
   | ViT-S/16   | 384           |

3. **Labels.** Provide a header-less CSV with one row per slide, where the first column is the slide id (matching the feature filename) and the second column is the binary pCR label (`1` = pCR, `0` = non-pCR):

   ```
   slide_id_1,0
   slide_id_2,1
   ...
   ```

   Cross-validation folds are created internally with stratified sampling, so no manual split files are required.

---

## Training

A training run is launched through `main.py`. The command below trains MCEN end-to-end with five-fold cross-validation on CONCH features; checkpoints and per-fold metrics are written under `--model_path`.

```bash
python main.py \
  --project=mcen_pcr \
  --title=mcen_conch_5fold \
  --dataset_root=/path/to/CONCH_features/TRAIN_COHORT \
  --label_path=/path/to/labels/TRAIN_COHORT.csv \
  --model_path=/path/to/output \
  --config=config/mcen_conch.yml \
  --model=mambamil --only_rrt_enc \
  --pool=attn --n_trans_layers=2 --da_act=tanh \
  --epeg_k=9 --crmsa_k=3 --all_shortcut \
  --input_dim=512 --cv_fold=5 --seed=42
```

The `--only_rrt_enc` flag together with the state-space aggregator is what instantiates the full **MCEN** model; removing the flag or changing `--model` yields the ablations and comparison baselines.

The most relevant options are:

| Flag | Role |
|------|------|
| `--model` | core sequence aggregator. MCEN uses the selective state-space (Mamba) aggregator **together with** `--only_rrt_enc`; the remaining choices (`attmil`, `gattmil`, `clam_sb`, `clam_mb`, `transmil`, `meanmil`, `maxmil`) are comparison baselines |
| `--only_rrt_enc` | activates MCEN's context re-embedding module ahead of the aggregator — the two together form the MCEN model (omit it to ablate the module) |
| `--epeg_k`, `--crmsa_k` | re-embedding module configuration |
| `--input_dim` | patch-feature dimension — must equal the encoder width from the table above |
| `--cv_fold` | number of cross-validation folds |
| `--config` | model configuration (`config/mcen_conch.yml`: number of classes, feature dim, activation, dropout) |
| `--region_num` | trade-off between GPU memory and sequence length (default `8`; raise it for very long slides) |

---

## Reference

```bibtex
@article{zhang2026mcen,
  title   = {Deep learning prediction of pathological complete response in breast cancer using Mamba architecture},
  author  = {Zhang, Wenchuan and Zhang, Shuwan and Li, Fengling and Zhao, Yuanyuan and Fu, Jing and Xiao, Xiuli and Yin, Ting and Lv, Qingjie and Yi, Yuhao and Bu, Hong},
  journal = {npj Digital Medicine},
  year    = {2026},
  doi     = {10.1038/s41746-026-02849-2}
}
```

## Acknowledgements

We gratefully build upon [Mamba](https://github.com/state-spaces/mamba), [MambaMIL](https://github.com/isyangshu/MambaMIL), [RRT-MIL](https://github.com/DearCaat/RRT-MIL), [CLAM](https://github.com/mahmoodlab/CLAM), [CONCH](https://github.com/mahmoodlab/CONCH), and [UNI](https://github.com/mahmoodlab/UNI).
